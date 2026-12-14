# Shared notebook workflow: line-by-line guide

This guide covers the shared cells in the eight individual model notebooks. The
[data exploration](data_exploration.md) and [model comparison](model_comparison.md)
notebooks reuse the preparation helpers. Line numbers below are local to each code
cell; the data-exploration notebook has a shorter setup cell because it does not
run forecasts.

## Code cell 1 — imports, configuration, and paths (52 lines)

- **Line 1 — `json`:** Python standard-library support for writing metric and
  run-summary objects as JSON. It is not a third-party dependency.
- **Line 2 — `warnings`:** Python standard-library warning controls. The notebook
  uses it to visibly flag splits whose training history is below the project's
  reference minimum, rather than silently presenting the result as well-supported.
- **Line 3 — `Sequence`:** A standard-library typing interface used to describe
  functions that accept an ordered sequence of feature values.
- **Line 4 — `Path`:** Python's standard path API. It joins folder/file names
  without hard-coding Windows or POSIX separators and is used to locate input data
  and create output folders.
- **Line 6 — `matplotlib.pyplot as plt`:** Matplotlib's state-based plotting
  interface. `plt.subplots`, `ax.plot`, labels, legends, and `savefig` build and
  write the time-series, forecast, and residual figures.
- **Line 7 — `numpy as np`:** NumPy supplies numeric arrays and vector operations.
  The notebooks use it to convert model results, calculate errors, build feature
  values, and return predictions in a consistent numeric shape.
- **Line 8 — `pandas as pd`:** pandas supplies DataFrames and indexed Series.
  It reads the CSV, parses timestamps, aggregates sales by period, splits the
  ordered series, aligns predictions to dates, and prepares tables for display
  and export.
- **Line 9 — `IPython.display`:** Jupyter's `Markdown` and `display` functions
  render section headings, DataFrames, and plots as notebook output. They are
  presentation helpers; they do not change the model or the split.

These are the shared imports. The model-specific cells add libraries only where
needed:

### Package map

| Import | What it does here |
|---|---|
| `statsmodels.tsa.arima.model.ARIMA` | Fits the non-seasonal ARIMA model to the training Series and produces its multi-step forecast. |
| `statsmodels.tsa.statespace.sarimax.SARIMAX` | Fits the seasonal ARIMA model through statsmodels' state-space implementation; the notebook sets a seasonal period for each frequency. |
| `prophet.Prophet` | Fits Prophet's trend and configured seasonal components from `ds` (dates) and `y` (training target), then returns `yhat` predictions. |
| `sklearn.ensemble.RandomForestRegressor` | Fits an ensemble of decision-tree regressors to lag/calendar features. `sklearn` is the import namespace provided by the `scikit-learn` package. |

Naive, Seasonal Naive, Croston SBA, and Weekly Profile are local Python functions.
They use pandas/NumPy for data and numeric operations but do not import a separate
modeling library. Flask is only used by the browser app, and `ipykernel` provides
the Jupyter runtime; neither is an import in the notebook's forecasting cells.

- **Lines 11–15:** Declare supported frequencies, use daily for the exploratory
  split/chart, select daily, weekly, monthly, and quarterly for model evaluation,
  choose a 70% training share, fix the random seed at 42, and reserve one test
  period for quarterly.
- **Lines 17–21:** Define seasonal period constants: 7 days, 52 weeks, 12 months,
  4 quarters, and 1 year.
- **Lines 23–29:** Search the current folder, its parents, and each parent's
  immediate children for `data/retail-daily-sales.csv`. Project discovery uses the
  bundled-data marker, not a fixed project-folder name.
- **Lines 30–41:** Resolve the matching project root or raise a clear
  `FileNotFoundError`; the notebook does not silently substitute another dataset.
- **Lines 42–44:** Set the input CSV and the project-local `notebooks/outputs/` folder,
  then create the output folder if needed.
- **Lines 45–48:** Reject unsupported exploratory or forecast frequencies.
- **Lines 49–52:** Print the resolved project path, exploratory frequency, forecast
  frequencies, and training share
  so the run configuration is visible.

The model runner always evaluates daily, weekly, monthly, and quarterly. `FREQUENCY`
only changes the earlier exploratory split and chart; it does not limit model forecasts.
The single chronological split is reused by each model for its frequency. No test
origin is moved forward and no model is refit on newly revealed test actuals.

`RANDOM_SEED = 42` is a shared configuration value, not a setting every model must
consume. Random Forest uses it as `random_state`; Prophet passes it as the optimizer
seed and uses 43 only for its explicit retry. The naive methods and the
statsmodels models use deterministic procedures here, so adding a random-state
parameter to them would not make their results more reproducible.

## Code cell 2 — notebook-local functions (121 lines)

### `clean_sales_rows`, lines 1–13

- **Lines 1–5:** Require `date` and `units_sold`. If either column is absent, raise
  a `ValueError` that names the missing columns.
- **Lines 6–8:** Copy the source frame, parse dates, and convert the target to a
  numeric type. Invalid values become missing values instead of being guessed.
- **Lines 9–10:** Remove exact duplicate rows, rows with unusable dates/units, and
  negative-unit records.
- **Lines 11–12:** Stop if no usable records remain.
- **Line 13:** Return the cleaned source rows with all original columns intact.
  Keeping the full row here ensures later duplicate checks compare complete source
  records; distinct store/product rows with the same date and units are still counted.

### `prepare_series`, lines 15–75

- **Lines 15–22:** Declare the function and reject missing required columns or an
  unsupported frequency.
- **Lines 24–31:** Independently re-parse and clean a copy. Because the input still
  has the original columns, exact-duplicate removal does not collapse distinct
  records that happen to share the same date and units.
- **Lines 33–36 — daily:** Normalize timestamps to calendar dates, sum all records
  for each date, and build a complete daily index from the first through last
  observed date.
- **Lines 37–51 — weekly:** Group by Monday-to-Sunday weeks (`W-SUN` periods whose
  timestamps start on Monday). Remove incomplete first/last weeks. If no complete
  week remains, raise an error. Missing dates inside a complete week are accounted
  for by the final reindexing step.
- **Lines 52–57 — monthly:** Sum units by calendar month, create every month between
  the endpoints, and label periods with their first day.
- **Lines 58–63 — quarterly:** Do the same at calendar-quarter granularity.
- **Lines 64–69 — yearly:** Do the same at calendar-year granularity.
- **Lines 71–75:** Reindex onto the complete calendar with `0.0` for missing
  periods, make the values numeric, name the date index, name the target
  `units_sold`, and return it.

Zero-filling is an explicit assumption: the source cannot prove that a date with no
rows truly had zero demand. Weekly aggregation excludes partial edge weeks to avoid
comparing partial periods with full weeks.

### `chronological_split`, lines 77–91

- **Lines 77–81:** Accept a series, training fraction, and optional fixed test count.
  Without a fixed count, validate the training fraction and use its integer-floor
  split point.
- **Lines 82–86:** When `test_periods` is supplied, require at least one test point
  while leaving at least one training point, then set the split from the end of the
  series.
- **Lines 87–91:** Create non-empty train/test copies and assert that the partitions
  do not overlap.

This is one chronological holdout, not multiple rolling test origins and not a
randomized split. Quarterly model evaluation supplies `test_periods=1`; daily,
weekly, and monthly use the 70/30 split.

### `calculate_metrics`, lines 94–121

- **Lines 94–98:** Convert actual and forecast values to arrays, calculate signed
  forecast errors (`forecast - actual`), then absolute errors.
- **Lines 99–100:** Compute WAPE: total absolute error divided by total absolute
  actual volume. If actual volume is zero, WAPE is undefined (`NaN`).
- **Lines 101–105:** Compute MAPE only where actual demand is non-zero. Zero-actual
  periods are excluded because percentage error would divide by zero.
- **Lines 106–110:** Calculate R-squared when there are at least two test values and
  the actuals vary; otherwise return `NaN`.
- **Lines 111–121:** Return MAE, RMSE, R-squared, WAPE, MAPE, their two
  `1 - error` complements, and the number of test and non-zero-MAPE periods.

The complements named “accuracy” are not hit rates or probabilities. See the
[metric FAQ](questions_and_glossary.md#what-do-the-metrics-mean).

## Code cell 3 — raw inspection (11 lines)

- **Line 1:** Read the project-local CSV into `raw`.
- **Lines 2–3:** Print its dimensions and show initial rows.
- **Lines 4–8:** Display each column's data type, missing count, and distinct
  non-null count. This helps identify parsing and quality issues before cleaning.
- **Lines 9–11:** Report exact duplicate rows and the raw date span.

## Code cell 4 — cleaning and target preparation (20 lines)

- **Lines 1–2:** Clean the records and prepare the selected-frequency target.
- **Lines 3–4:** Independently parse the raw date and target columns so the notebook
  can count invalid values before discarding them.
- **Lines 5–15:** Assemble a cleaning summary: raw rows, duplicates, invalid dates
  and units, negative units, retained/removed records, distinct recorded dates, and
  resulting period count.
- **Line 16:** Display the summary.
- **Line 17:** State the missing-period and partial-week assumptions.
- **Lines 18–20:** Show a sample of cleaned records, the start of the target series,
  and descriptive statistics.

## Code cell 5 — reproduction checks (20 lines)

- **Line 1:** Record expected target lengths for the checked-in source:
  daily 727, weekly 103, monthly 24, quarterly 8, yearly 2.
- **Lines 2–5:** Calculate expected train/test sizes: 70/30 for daily, weekly,
  monthly, and yearly; quarterly reserves the final period for testing.
- **Line 6:** Prepare each supported frequency and measure its length.
- **Lines 7–16:** Build a readable comparison table of expected and reproduced
  period counts and split sizes.
- **Line 17:** Display that table.
- **Line 18:** Assert that the CSV still has the expected 1,000 source rows.
- **Line 19:** Assert that all five prepared-series counts still match. If the
  source data changes, the notebook stops here instead of presenting stale
  “reproduction” values as valid.
- **Line 20:** Confirm the checks passed.

Expected sizes are daily 508/219, weekly 72/31, monthly 16/8, quarterly 7/1,
and yearly 1/1. Quarterly training remains below the reference minimum of eight.

## Code cell 6 — split summary and chart (25 lines)

- **Line 1:** Create the single chronological split.
- **Line 2:** Declare the lab's reference minimum training sizes.
- **Lines 3–4:** Look up the selected minimum and flag whether this split meets it.
- **Lines 5–10:** Build train/test summaries with date bounds, counts, means, minima,
  and maxima.
- **Lines 11–12:** Display the summary and minimum status.
- **Lines 13–17:** If the training partition is below the lab minimum, issue a visible
  warning. This happens for quarterly (7 training periods vs 8 recommended) and
  yearly (1 vs 4); it does not silently claim those splits are sufficient.
- **Lines 18–25:** Plot the target over time, mark the split, shade the test block,
  add labels/legend, and render the figure.

The minimums are reference guidance, not a guarantee of accuracy. A short training
history can still allow a simple model to run while making its score unstable.

## Where the forecast variables are defined

The individual model function usually does not read the CSV, create its split,
or calculate scores. Those jobs are divided among shared cells and the model
cell:

| Variable(s) | Location | Role |
|---|---|---|
| `FREQUENCIES`, `FREQUENCY`, `FORECAST_FREQUENCIES` | Code cell 1, lines 11–13 | `FREQUENCIES` lists all supported aggregation labels; `FREQUENCY` selects only the exploratory series and chart; `FORECAST_FREQUENCIES` controls the model-evaluation loop (daily, weekly, monthly, quarterly). |
| `TRAIN_SHARE`, `QUARTERLY_TEST_PERIODS` | Code cell 1, lines 14–15 | Set the usual chronological training fraction to 0.70 and the quarterly holdout size to one period. |
| `RANDOM_SEED` | Code cell 1, line 16 | Shared value 42. Random Forest uses it as `random_state`; Prophet uses it as its first fit seed. It is not a parameter for every model. |
| `*_SEASONAL_PERIOD` constants | Code cell 1, lines 17–21 | Define cycle lengths used by Seasonal Naive, SARIMA, and daily Random Forest features. The value 7 means seven observations at the selected frequency when used for seasonal cycles, not universally seven calendar days. |
| `raw`, `cleaned`, `series` | Code cells 3–4 | `raw` is loaded from the CSV; `cleaned` is produced by `clean_sales_rows(raw)`; `series` is the prepared series for the exploratory `FREQUENCY`. |
| `date`, `units_sold` | Source CSV and code cell 2's `prepare_series` | `date` provides the time axis and `units_sold` is the forecast target. `prepare_series` aggregates units at the selected frequency and returns a dated Series named `units_sold`. |
| `evaluation_series` | Code cell 8, inside the frequency loop | A separate prepared target for the current `evaluation_frequency`; the model evaluation does not simply reuse the exploratory `series`. |
| `evaluation_train`, `evaluation_test` | Code cell 8, inside the frequency loop | The single chronological split of `evaluation_series`. `evaluation_train` is supplied as the model's `train`; `evaluation_test.index` is supplied as the model's future `index`. The test values are retained for scoring but are not passed to the model function. |
| `MODEL_NAME`, `MODEL_SLUG`, `IS_DAILY_ONLY` | Code cell 8, lines 1–3 | Identify the current model run and create a daily-only applicability gate for Weekly Profile. They do not alter any of the seven general model equations; the gate only skips Weekly Profile at non-daily frequencies. |
| `train`, `index`, `frequency` | Parameters in each model function in code cell 7 | Local names inside that function. They correspond to `evaluation_train`, `evaluation_test.index`, and `evaluation_frequency` at the code cell 8 call site. A model may discard `frequency`; Prophet and Random Forest use it to configure features. |
| `forecast_values` | Code cell 8, immediately after the model call | Raw one-dimensional model output converted to float NumPy values. The runner verifies its length and that all values are finite. |
| `prediction` | Code cell 8, after validation | Dated pandas Series made from the forecast values, clipped below at zero and indexed by `evaluation_test.index`. This is the aligned forecast used for metrics and tables. |
| `metrics`, `prediction_table` | Code cell 8, after `prediction` exists | `metrics` compares the forecast with `evaluation_test`; `prediction_table` displays actuals, predictions, and signed errors by date. They are evaluation outputs, not model inputs. |
| `frequency_results`, `frequency_status` | Code cell 8 | Store successful per-frequency series/splits/forecasts/metrics and explicit failed or not-applicable status details. |

This separation matters for variable tracing: for example, an individual model's
`train` parameter is not the whole `series`; it is the `evaluation_train` slice
created for one frequency by the fixed chronological split. Likewise, the
function returns an unindexed NumPy vector; the shared runner creates the
date-indexed `prediction` Series after validating the result.

## Code cells 7–11 — individual model notebook workflow

The unique model definition is in **code cell 7**; see that notebook's guide.

### Section 8 — frequency-specific forecast results

The model-runner code cell fits each applicable frequency and stores its split,
metrics, and full test-period prediction table. It does not print all results in one
large output. Four Markdown/code-cell pairs follow: **Section 1 - Daily**,
**Section 2 - Weekly**, **Section 3 - Monthly**, and **Section 4 - Quarterly**.
Each pair displays that frequency's split sizes, a one-row metrics table, and the
complete date-by-date prediction table. A failed or not-applicable frequency displays
its explicit status in its own section.

Expected train/test sizes are daily 508/219, weekly 72/31, monthly 16/8, and
quarterly 7/1. Quarterly is below the reference training minimum of 8, and its
single-test-point score should be treated cautiously.

### Section 9 — frequency-specific metric summary

The notebook prepares one combined metrics frame for saving, then displays separate
one-row tables under the same four frequency sections. Not-applicable and failed
frequencies display their status instead of an empty or misleading metrics row.

### Section 10 — individual forecast graphs

One chart helper creates a single figure at a time. Each available frequency has
three separately titled graph sections and code cells:

- **Graph 1:** holdout actuals versus predictions.
- **Graph 2:** full actual history with the forecast and test-start marker.
- **Graph 3:** residuals (`actual - prediction`).

Each figure is rendered independently and saved as its own frequency-specific PNG
under `notebooks/outputs/`. Weekly Profile has graphs only for daily forecasts;
its other frequency sections show the not-applicable status.

### Section 11 — save outputs and verify the split

Save combined metrics and date-by-date predictions with a `Frequency` column,
plus a JSON metric report and the three separate graph files per successful
frequency. Save status details when a model failed or was not applicable. Verify
every successful training block precedes its test block and predictions align
with test dates; actual test values are joined only after prediction generation.

