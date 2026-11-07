# F_UI_enhancement Tasks

Status: Implementation complete; automated validation passed; screenshot capture and user review pending.

## 1. Close Design Decisions

- [x] Accept one calendar-day JSON file at a time; reject trailing-24-hour documents.
- [x] Display Duration in decimal hours to one decimal place.
- [x] Remove data-availability and sleep/bout panels; keep the local chat box below the main widgets.
- [x] Replace estimated-unlabelled spans with same-color predicted-activity spans using a black diagonal `/` pattern; leave missing estimates unlabelled.
- [x] Show non-wear candidates as unlabelled while the non-wear control is off.
- [x] Use a distinct muted treatment and tooltip source for SD_VM non-wear candidates.
- [x] Use same-class fill with native Plotly diagonal hatching to distinguish estimated activity bars from reference bars.
- [x] Fall back to the local start date when `selected_date` is null.
- [x] Show user-friendly finite MET ranges and one-sided MET bounds, sleep as N/A, and all valid-unlabelled time in the one-decimal disclaimer.

## 2. Data Transformations

- [x] Add tested table-value transformations for Duration and MET modes, including source separation, totals, sleep N/A, and unbounded MET upper bounds.
- [x] Calculate disclaimer hours from all `valid_unlabeled` minutes.
- [x] Add tested epoch-to-span aggregation that merges contiguous intervals only when category and source match.
- [x] Cover reference labels, estimated activity, non-wear candidates, omitted ambiguous intervals, invalid/gap intervals, and partial-day boundaries.

## 3. Streamlit UI

- [x] Add top-level JSON upload and calendar-day-only validation feedback.
- [x] Show participant/date heading after a valid file is selected.
- [x] Render the activity metrics table before the graph with the agreed selector and columns.
- [x] Render the horizontal timeline with required category order, 24-hour default, and 12/24-hour control.
- [x] Add independent estimated-activity and estimated-non-wear checkboxes, both off initially.
- [x] Reset both checkboxes and Plotly state when uploaded JSON content changes.
- [x] Add source-aware hover details for start, end, and duration; use a responsive chart layout.
- [x] Preserve chat below the main widgets; omit the availability and sleep/bout panels.

## 4. Verification And Review

- [x] Add focused tests for table calculations, span merging, and all four checkbox combinations.
- [x] Extend Streamlit `AppTest` coverage for empty, invalid, trailing-24-hour, partial-day, and calendar-day inputs.
- [x] Test that removed panels stay absent and friendly MET labels render in both table modes.
- [x] Test that both estimate toggles reset when switching uploaded JSON files.
- [x] Run the full test suite (53 passed) and config validation.
- [x] Review a representative full calendar-day document with reference, estimated, non-wear-candidate, and unlabelled intervals; tests cover ambiguous and gap omission.
- [ ] Capture screenshots for the table-first layout and both chart time formats. The current integrated browser screenshot tool only captures the lower panel despite resetting Streamlit's inner scroll container.
- [ ] Obtain user review of the rendered order and appearance before merging.