# Data exploration notebook explanation

Notebook: [`data_exploration.ipynb`](../notebooks/data_exploration.ipynb)

This notebook follows the project's data-exploration workflow for its five
frequencies and zero-filled target series. The repeated setup and helper lines
are explained in the [shared workflow guide](shared_workflow.md).

## Packages used in this notebook

- **pandas (`pd`):** reads the CSV into a DataFrame, parses date and sales
  columns, groups rows into daily/weekly/monthly/quarterly/yearly totals, and
  creates the indexed Series used for summaries and charts.
- **NumPy (`np`):** supplies numeric-array operations for summary calculations;
  it does not fit a forecasting model in this notebook.
- **Matplotlib (`plt`):** renders the frequency summary charts and saves PNG
  images under `notebooks/outputs/`.
- **IPython display (`Markdown`, `display`):** formats headings and DataFrames
  in the notebook output so the analysis can be read in sections.
- **Python standard library (`Path`, `json`, `warnings`):** locates project
  files, writes structured results, and surfaces small-sample warnings. These
  modules are included with Python and are not installed from `requirements.txt`.

This is descriptive analysis only: there is no model package call, forecast fit,
or rolling test-origin evaluation in this notebook.

## Code cells

1. **Cell 1 — Setup, 47 lines:** Locate the bundled CSV, configure the selected
   frequency, and create the output directory.
2. **Cell 2 — Helpers, 121 lines:** Clean rows, aggregate the target, create a
   chronological split, and calculate common metrics. The data-exploration
   notebook does not fit a model, so the metric helper is available for consistency
   but is not used to score forecasts.
3. **Cell 3 — Inspection, 11 lines:** Read the raw CSV and display shape, sample
   values, column types, missing counts, distinct counts, duplicate count, and
   date span.
4. **Cell 4 — Cleaning/preparation, 20 lines:** Create the cleaned rows and
   selected-frequency series. Display cleaning counts, a sample, the start of the
   target, and descriptive statistics.
5. **Cell 5 — Reproduction, 20 lines:** Rebuild all five frequencies, compare their
   lengths with checked-in reference counts, show expected split sizes (70/30
   except for quarterly's one-period holdout), and
   assert the CSV has 1,000 rows and the prepared counts match.

## Code cell 6 — frequency summary and visual exploration (45 lines)

- **Lines 1–2:** Build a prepared series for every supported frequency.
- **Lines 3–16:** Create one summary row per frequency: period count, first/last
  date, zero periods, total/mean/median units, and min/max units.
- **Line 17:** Display the frequency summary.
- **Lines 19–23:** Split the currently selected target chronologically and
  summarize its date ranges and counts. Quarterly uses seven training periods
  and the final quarter as its single test point; other frequencies use 70/30.
- **Line 24:** Display that split summary.
- **Line 25:** Assert train precedes test.
- **Lines 27–35:** Plot the selected-frequency series and its histogram. The
  vertical line marks the descriptive train/test boundary; no forecasting occurs.
- **Lines 37–39:** Group cleaned rows into recorded daily totals, then reindex to
  every calendar day with zero for dates with no records.
- **Lines 40–45:** Plot recorded daily totals and the zero-filled daily calendar
  together so the impact of the missing-date assumption is visible.

The two daily lines use different meanings: “recorded sales dates” only has dates
with source records; the calendar series inserts zeros for missing dates.

## Code cell 7 — saved exploration outputs (10 lines)

- **Lines 1–3:** Choose filenames for the frequency summary CSV, selected target
  CSV, and selected-frequency plot.
- **Lines 4–6:** Save those three files below `notebooks/outputs/`.
- **Lines 7–9:** Print each saved path.
- **Line 10:** Display a preview of the prepared series.

## Questions this notebook answers

- What is in the raw CSV and which columns have missing or distinct values?
- How many exact duplicate, invalid, missing, or negative-unit rows are found?
- What target does each aggregation frequency produce?
- How many periods and zero periods exist at each frequency?
- What weekly boundary rule is applied? Partial first and last weeks are omitted;
  the summary shows the resulting included date range rather than enumerating
  every discarded edge-week row.
- How much does daily zero-filling change the appearance of the source series?
- Do the known dataset counts still reproduce?

For data assumptions and the meaning of the 70/30 split, see
[Questions and glossary](questions_and_glossary.md).

