# F_UI_enhancement Specification

Status: Implemented; automated validation passed; user review pending.

## User Flow

1. A single-file JSON input appears at the top of the page.
2. The selected JSON is parsed and validated using the existing activity-day schema validation.
3. Only `calendar_day` documents are rendered. Invalid files and trailing-24-hour documents receive a clear, actionable message.
4. The page shows `Participant: <ID>` on the left and `Date: <YYYY-MM-DD>` to its right.
5. The participant activity metrics table appears before the timeline graph.

If `window.selected_date` is null, derive the displayed date from the local date in `window.start_local`.

## Activity Metrics Table

The table title is `Participant activity metrics`. A selector beside it offers `Duration` and `MET`. Its columns are:

| Activity | Duration or Mobile Equivalent of Task | Estimated* | Total |
| --- | --- | --- | --- |

Rows appear in this order: sleep, sedentary, light, moderate-vigorous.
The second column heading is `Duration` in Duration mode and `Mobile Equivalent of Task` in MET mode.

- Duration mode reads `reference_labeled_minutes` for the first value and `estimated_unlabeled_minutes` for Estimated. Display each in hours to one decimal place; Total is the sum of those displayed values.
- MET mode reads category-implied bounds from `met_minute_summaries.reference_labeled` and `.estimated_unlabeled`, converting MET-minutes to MET-hours by dividing by 60. Keep one decimal place for nonzero values, omit `.0` for zero, and simplify the bounds to friendly ranges or one-sided inequalities.
- Present finite MET intervals as `lower-upper MET-h` (for example, `0-2.4 MET-h`). Present one-sided intervals as `>X MET-h` or `<X MET-h`, without `no finite upper bound` wording.
- Sleep is `N/A` in all MET columns.
- Total adds the displayed reference and estimated bounds, separately for lower and upper bounds. An unbounded upper input keeps the total upper bound unbounded.
- Under the table, show `* Estimated from X hours of unlabelled data`. Compute X from `data_availability_minutes.valid_unlabeled / 60`, so the denominator includes all valid unlabelled statuses, not only time given an activity prediction. Display X to one decimal place.

## Activity Timeline

Render the graph below the table. The chart is a horizontal time-of-day interval view.

- X-axis spans the calendar day from `00:00` through `23:59`; 24-hour labels are the default. A segmented control below the axis switches labels between 12-hour and 24-hour formats without changing the data.
- Use participant-local timestamps. A partial day displays only observed intervals; do not fill or extrapolate missing time.
- Y-axis categories, bottom to top: sleep, sedentary, light, moderate-to-vigorous, unlabelled, non-wear.
- Always show the four activity categories. Show `unlabelled` only when it has displayed intervals; omit the non-wear category when estimated non-wear is off and include it when on.
- Merge only temporally contiguous epochs with identical category and source. Do not merge across a gap, invalid interval, source change, or category change.
- Hovering any displayed span reports start time, end time, and duration. Include source in the tooltip so reference and estimated spans remain distinguishable.

### Timeline Sources And Controls

| JSON status/source | Timeline behavior |
| --- | --- |
| `reference_labeled` with a supported `reference_label` | Solid span on the matching activity row. |
| `estimated_unlabeled` with `estimated_state`, when estimated activity is on | Same class-color fill with black diagonal `/` hatching on the predicted activity row; do not duplicate it on the unlabelled row. |
| `estimated_unlabeled` when estimated activity is off, or with no displayable estimate | Unlabelled span. |
| `nonwear_candidate`, when estimated non-wear is on | Distinct muted span on the non-wear row, qualified as an SD_VM candidate. |
| `nonwear_candidate` when estimated non-wear is off | Unlabelled row, with the SD_VM-candidate source retained in the tooltip. |
| `nonwear_or_sleep_ambiguous` | Omit from the timeline; do not relabel as non-wear or activity. |
| `invalid_or_gap` | Omit from spans, leaving a visible gap. |

The `estimated activity` and `estimated non-wear` checkboxes are independent and both start unchecked. Their four combinations must follow this mapping. Controls sit to the right of the chart on wide screens and stack accessibly on narrow screens.
- When the uploaded JSON content changes, reset both estimate checkboxes to off and give the Plotly chart a new document revision so the previous file's visual state cannot persist.

## Compatibility And Non-Goals

- Keep the existing schema as the input contract; no estimator, non-wear algorithm, or JSON-export changes are part of this UI feature.
- Keep calendar-day mode only in this UI. Existing trailing-24-hour exports remain valid artifacts but are not rendered here.
- Do not represent non-wear candidates as ground truth.
- Do not render the data availability or sleep/bout panels. Keep the existing Ollama/local deterministic chat below the main widgets.
- Reference and estimated activity bars use the same class-color fill. Estimated activity uses a black diagonal pattern; reference activity remains solid.