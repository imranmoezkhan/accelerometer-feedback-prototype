# F_UI_enhancement Plan

Status: Implementation complete; user review pending.

## Goal

Replace the current participant/window-selection presentation with a calendar-day JSON workflow, a source-separated participant activity table, and an interactive time-of-day timeline. Preserve validated JSON as the UI boundary and avoid changing the estimator or non-wear detector in this feature.

## Confirmed Decisions

- Finish Task 10 before beginning this feature. User verification is complete; live Ollama inference remains unavailable and documented separately.
- Accept exactly one calendar-day activity JSON at a time. Trailing-24-hour JSON is out of scope for this UI.
- Put the activity metrics table before the graph for the first review.
- Show reference, eligible-unlabelled estimate, and their sum in the table.
- Display durations in decimal hours to one decimal place; Total adds the displayed source values.
- In MET mode, display category-implied MET-minute bounds converted to MET-hours, to one decimal place. Sleep is N/A.
- Format finite MET bounds as friendly `lower-upper MET-h` ranges; format one-sided bounds as `>X MET-h` or `<X MET-h` without estimator-bound qualifiers.
- Omit the data-availability and sleep/bout panels after the timeline; keep the chat below the main widgets.
- The estimate disclaimer uses all valid unlabelled time, including non-wear candidates and sleep/non-wear-ambiguous time.
- Display the disclaimer hours to one decimal place.
- Merge adjacent epochs only when their category and source match and their times are contiguous.
- Default to 24-hour axis labels; estimated activity and estimated non-wear controls start unchecked.
- Reset both estimate controls when the uploaded JSON changes; use a document-specific Plotly key/revision to prevent stale trace state.
- Show SD_VM `nonwear_candidate` intervals when estimated non-wear is enabled; omit `nonwear_or_sleep_ambiguous` intervals.
- Use same class-color fill for reference and estimated activity; distinguish estimates with Plotly's native black diagonal `/` pattern.
- When estimated activity is off, display eligible unlabeled intervals on the unlabelled row. When on, show displayable estimates there instead, without duplication.
- When estimated non-wear is off, keep candidates on the unlabelled row with their candidate source in the tooltip.
- Fall back to the local date in `window.start_local` if `selected_date` is null.
- Omit data-availability and sleep/bout panels; retain the existing Ollama/local deterministic chat below the main widgets.

## Sequence And Status

1. [x] Capture the decisions and acceptance criteria in this feature spec.
2. [x] Add tested table transformations and merged timeline spans.
3. [x] Replace participant/window selectors with a validated single-file calendar-day upload.
4. [x] Render the table first, then the interactive timeline with source-aware hover, time-format control, and estimate toggles.
5. [x] Run the full test suite and config validation; render a representative full calendar-day JSON in the browser and cover partial-day behavior in AppTest.
6. [x] Apply the user's visual-review refinements: remove secondary panels, simplify MET labels, and use dashed estimated-bar outlines.
7. [ ] Obtain user review of the revised appearance before merging.

## Risks And Guardrails

- `nonwear_candidate` is a detector candidate, not confirmed wear-status ground truth. Keep that qualification in the legend or tooltip.
- Never count an interval twice on the graph. Every displayed interval has one category/source at a time; ambiguous and invalid/gap intervals are omitted rather than relabeled.
- Keep participant-local timestamps and partial-window behavior. Do not extrapolate unrecorded periods.
- Use a directly pinned Plotly dependency for interactive interval bars, hover support, and native pattern fills.
- Screenshot artifact capture remains pending because the integrated browser screenshot tool currently captures the lower page panel even after resetting Streamlit's inner scroll container; automated tests and the accessibility tree verify the table/chart content and controls.