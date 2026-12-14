# Model comparison notebook explanation

Notebook: [`model_comparison.ipynb`](../notebooks/model_comparison.ipynb)

This notebook evaluates the seven general models at daily, weekly, monthly, and
quarterly frequencies. Daily, weekly, and monthly use chronological 70/30
holdouts; quarterly uses seven training periods and one final-quarter test point.
Weekly Profile is daily-only and is marked not applicable at other frequencies.
The notebook does not use rolling test origins or reveal test actuals during prediction. The
[shared workflow guide](shared_workflow.md) explains the repeated data and split
cells.

## The seven general models

The seven refers to the models registered for all four evaluation frequencies.
Weekly Profile is an additional, eighth method in the code cell, but it is a
daily-only profile-based method and is not one of those seven general models.

| Model | What it forecasts | Key model variables/configuration | Detailed definition |
|---|---|---|---|
| Naive | Repeats the last training value at every future step. | `train.iloc[-1]`, `len(index)`; `frequency` is unused. | [Naive guide](naive.md) |
| Seasonal Naive | Repeats the value from one seasonal cycle earlier. | `period` selected by `frequency`; `history` appends generated forecasts for horizons beyond one cycle. | [Seasonal Naive guide](seasonal_naive.md) |
| ARIMA(1,1,1) | Forecasts the non-seasonal series after one difference using one AR and one MA term. | `order=(1,1,1)`, `fitted`, `steps=len(index)`; no seasonal order. | [ARIMA guide](arima.md) |
| SARIMA | Forecasts with non-seasonal and seasonal AR/difference/MA terms. | `order=(1,1,1)`, `seasonal_order=(1,1,1,period)`, `period` selected by frequency. | [SARIMA guide](sarima.md) |
| Prophet | Fits a date-based trend and configured additive weekly seasonality. | Training frame columns `ds`/`y`; `prophet_options`, `RANDOM_SEED`, future `ds`, output `yhat`. | [Prophet guide](prophet.md) |
| Random Forest | Learns from prior-demand lags and cyclic calendar features, then forecasts recursively. | `feature_rows`, `targets`, `_forest_features`, `RANDOM_SEED`, recursive `history`. | [Random Forest guide](random_forest.md) |
| Croston SBA | Estimates a constant intermittent-demand rate from smoothed positive sizes and intervals. | `alpha=0.1`, `smoothed_size`, `smoothed_interval`, SBA rate. | [Croston SBA guide](croston_sba.md) |

The precise inputs and result variables shared by every model are in
[Where the forecast variables are defined](shared_workflow.md#where-the-forecast-variables-are-defined).

## Code cells 1–6 — shared setup

These include a 52-line setup, 121-line helpers, raw inspection, cleaning,
reproduction, and exploratory split cells. The `FREQUENCY` setting only chooses
the exploratory split/chart; model evaluation always runs the four requested
frequencies. The reference train/test sizes are daily 508/219, weekly 72/31,
monthly 16/8, and quarterly 7/1. Quarterly training remains below the eight-period
reference minimum.

## Code cell 7 — all model implementations (216 lines)

This cell contains the same local model code as the individual notebooks. It
imports each model library where required and defines model functions.
pandas/NumPy support the
common data and numeric operations; the model-specific packages are statsmodels
for ARIMA/SARIMAX, Prophet for trend/seasonal forecasts, and scikit-learn for
Random Forest. The other four methods are implemented directly in Python with
pandas/NumPy. See the [package map](shared_workflow.md#package-map)
for import roles and the individual model guides for line-by-line details.

- **Lines 1–3, `forecast_naive`:** Repeat the last training value. See
  [Naive](naive.md).
- **Lines 5–22, `forecast_seasonal_naive`:** Repeat the value one seasonal period
  back, feeding predictions back for later seasonal cycles. See
  [Seasonal Naive](seasonal_naive.md).
- **Lines 24–28, ARIMA import and `forecast_arima`:** Fit ARIMA(1,1,1) and predict
  the requested test length. See [ARIMA](arima.md).
- **Lines 30–50, SARIMA import and `forecast_sarima`:** Fit seasonal ARIMA with
  frequency-specific period. See [SARIMA](sarima.md).
- **Lines 52–90, Prophet import and `forecast_prophet`:** Fit Prophet with
  LBFGS, fixed seed, and a lower-prior retry. See [Prophet](prophet.md).
- **Lines 92–110, `_forest_features`:** Build lag/calendar predictors.
- **Lines 111–142, `forecast_random_forest`:** Fit the forest and recursively
  produce test predictions. See [Random Forest](random_forest.md).
- **Lines 144–164, `forecast_croston_sba`:** Estimate the SBA intermittent-demand
  rate. See [Croston SBA](croston_sba.md).
- **Lines 166–216, `forecast_weekly_profile`:** Allocate an estimated weekly
  level over future weekdays; daily-only. See [Weekly Profile](weekly_profile.md).

All model functions receive one training partition and its future test dates.
The following loop makes one fit/prediction call for each applicable
model-frequency pair; it does not create rolling origins or feed test actuals
back into later predictions.

## Code cell 8 — run models for all four frequencies (93 lines)

- **Lines 1–11:** Register seven general models and initialize result/status
  collections.
- **Lines 12–20:** For each frequency, prepare a separate target series; use
  70/30 for daily, weekly, and monthly, and a one-period holdout for quarterly.
  Print a warning when the training block is below the reference minimum.
- **Lines 22–31:** Add Weekly Profile only to the daily run; record its other
  frequencies as not applicable.
- **Lines 33–55:** Fit eligible models using training values and test dates.
  Validate prediction length and finite values, clip negative values, and record
  recognized fit/data/numerical errors without hiding them.
- **Lines 57–74:** Calculate per-model metrics and retain the series, splits,
  forecast frame, and table for each successful frequency.
- **Lines 75–82:** Display each frequency's split, complete metrics table, and
  every test date with its actual and model predictions.
- **Lines 84–93:** Show per-frequency failures and not-applicable status.

Quarterly has seven training periods against the reference minimum of eight and
only one test point. Its result is displayed with a warning and should be treated
cautiously.

## Code cell 9 — combined metric summary (9 lines)

Combine the successful per-frequency metric tables so models can be compared
across the different aggregation levels. Full prediction tables were displayed
in the preceding cell.

## Code cell 10 — plots and residuals (32 lines)

For each frequency, compare actual test data with model forecasts, overlay the
forecasts on the full history, and compare residual distributions in one three-panel
diagnostic chart.

## Code cell 11 — save and leakage checks (46 lines)

Save combined metrics and date-by-date forecasts with a `Frequency` column,
plus a JSON report and a model-status CSV. Verify each training block precedes
its test block and each forecast index matches the corresponding test dates.
Test actuals are used only after predictions have been generated.

The complete metric definitions, interpretation, and fixed-holdout behavior are in
[Questions and glossary](questions_and_glossary.md).

