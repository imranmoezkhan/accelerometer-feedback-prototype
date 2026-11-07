# Task 1 Data Quality Audit

## Method

Read the ten Parquet files sequentially using PyArrow 26.0.1 in the existing Python 3.14.2 runtime. The scan was batched and read-only; source data were not modified. Timestamps were treated as participant local wall-clock time. The audit checked schema, sample counts, timestamp deltas, axis finite/range values, label distribution, and recording-start-aligned 10-second label purity.

Participant-level results are in [data_availability_by_participant.csv](data_availability_by_participant.csv).

## Findings

- Files contain 7,307,852–11,430,001 samples and span 20.3–31.8 hours by first/last timestamp. Label missingness ranges from 24.7% (P007) to 69.0% (P009).
- All ten files have zero null timestamps, zero non-finite acceleration samples, zero non-positive timestamp deltas, and nominal adjacent deltas exactly 10 ms.
- P008 has one exceptional timestamp gap of 6,744.14 seconds (112.4023 minutes), from local-clock 2016-03-10 13:34:30.540 to 15:26:54.680. Its wall-clock span is 28.5 hours; sample-equivalent time is 26.63 hours. Keep the gap as `invalid_or_gap`; do not fill it.
- There are 1,176 axis samples with absolute acceleration >8 g, but none >12 g. The largest absolute value is about 8.306 g. Treat isolated excursions beyond the nominal ±8 g range as QC flags, not automatic epoch exclusions.
- In 1,040 complete 15-minute windows, no window had >30% of samples on any axis at or above 7.5 g. The maximum observed fraction was 0.16% (P007).
- At 10-second epochs, every epoch containing reference samples has a unique dominant class with at least 90% of non-null labels. No ties or epochs below the configured 50% purity threshold occurred. Thus the approved threshold retains all currently labeled epochs; `mixed_label` remains important for transitions and future data.
- Label imbalance remains important: P004 has 120 labeled sleep minutes and P006 has 800; P009 has only 378 total labeled minutes across all classes. Keep all participants and report their support/availability separately.

## Threshold Sensitivity

- **Timestamp gaps:** factors 1.5, 2, and 10 times the nominal 10 ms period all flag only P008's single 112.4-minute gap; no other timestamp intervals change status.
- **Clipping fraction:** with the 7.5 g rail band, a 0.1% per-axis fraction limit flags four 15-minute windows in P007. Limits of 1%, 10%, and 30% flag no windows. The configured 30% limit follows the GGIR quality guidance and produces no clipping exclusions in these recordings.
- **Label purity:** thresholds 0.50, 0.70, and 0.90 retain all labeled 10-second epochs; no ties were observed. V1 remains at the requested configurable 0.50 threshold.

## Task 1 Configuration Decisions

- `quality.max_nonfinite_fraction: 0.0`: any non-finite raw axis sample invalidates its epoch; none were observed.
- `quality.timestamp_gap_factor: 1.5`: flag adjacent timestamps more than 1.5 × 10 ms apart. This catches P008's gap while leaving all nominal intervals unchanged.
- `quality.out_of_range_policy: flag_only`: report values beyond ±8 g; do not discard an epoch solely for small isolated overshoots.
- Clipping QC: 900-second windows stepped by 900 seconds; near-rail margin 0.5 g (absolute value ≥7.5 g); candidate if any axis exceeds a 0.30 fraction; severe flag for any absolute sample >12 g. No window or severe event met the criteria.
- `processing.epoch_seconds: 10`; `labels.min_label_purity: 0.50`; unique-majority rule with ties as `mixed_label`.

The clipping defaults use a documented signal-QC convention (15-minute windows, 0.5 g rail margin, and 30% threshold); they are QC flags, not activity thresholds. They do not prove recordings are free of every sensor fault. SD_VM remains a wear heuristic because no independent wear-status reference is supplied.
Resolved `configs/pipeline.yaml` SHA-256: `1e40d09434cc46c669f649d33358f04d4c3c35de94f1eef20ec2de64840db3e6`.
