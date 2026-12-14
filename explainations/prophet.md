# Prophet notebook explanation

Notebook: [`05_prophet.ipynb`](../notebooks/05_prophet.ipynb)

## What this model does

Prophet fits a trend model to training dates and units, then predicts the requested
test dates. This notebook disables yearly seasonality, enables weekly seasonality
only for daily frequency, and uses an additive seasonality mode.

## Model definition and variable map

Prophet represents the target as a trend plus configured seasonal effects and
an error term. With this notebook's additive mode, the active components are
combined additively rather than scaled as percentages of the trend. Its default
linear trend uses changepoints to allow slope changes; `changepoint_prior_scale`
controls how readily those changes are allowed. The notebook does not add
holidays, custom seasonalities, or external regressors.

| Variable | Meaning and where it comes from |
|---|---|
| `train` | Training Series passed by code cell 8 as `evaluation_train`; Prophet never receives the holdout target. |
| `index` | Future holdout `DatetimeIndex`, passed by code cell 8 as `evaluation_test.index`. Unlike ARIMA, Prophet uses the actual dates to make its future frame. |
| `frequency` | Selects whether built-in weekly seasonality is enabled: it is true only when `frequency == "daily"`. |
| `frame` | A DataFrame built from training values with Prophet-required columns: `ds` is the training date and `y` is observed units. |
| `prophet_options` | Configuration dictionary: weekly seasonality conditional on daily data; daily and yearly seasonality off; additive mode; initial changepoint prior 0.05. |
| `model` | First configured `Prophet` instance, fitted with `RANDOM_SEED`, LBFGS, and 1,000 iterations. `RANDOM_SEED` is defined in shared code cell 1 as 42. |
| `first_error` | The first caught `RuntimeError`; used in the final error message if the retry also fails. |
| `retry_options`, `retry` | A second configuration/instance used only after the first `.fit()` raises `RuntimeError`. It lowers the changepoint prior to 0.01 and uses seed 43. |
| `future` | A DataFrame containing only future `ds` dates from `index`; it has no `y` column and therefore no actual test values. |
| `model.predict(future)["yhat"]` | Prophet's point prediction column; converted to a float NumPy array for the common runner. |

The definition is in code cell 7, lines 1–39. Code cell 8 creates the fixed
training/test split and passes `evaluation_train` and `evaluation_test.index`.
The shared configuration, splitting, and output variables are mapped in the
[shared workflow guide](shared_workflow.md#where-the-forecast-variables-are-defined).

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Line 1:** Import Prophet's estimator. pandas constructs the input frames and
  NumPy normalizes the returned values; neither is the forecasting model.
- **Line 2:** Declare the function inputs: training Series, requested future
  dates, and frequency.
- **Line 3:** Build `frame` with Prophet's required names: `ds` for dates and
  `y` for training target values. No test actuals are copied here.
- **Lines 4–10:** Build `prophet_options`. Weekly seasonality is enabled only
  for daily data; daily and yearly are disabled for all frequencies; additive
  mode and a 0.05 changepoint prior are selected.
- **Lines 11–18:** Create `model` and make the first fit attempt. `seed`,
  `algorithm`, and `iter` configure reproducibility/optimization; the target
  data remains `frame`.
- **Lines 19–24:** Catch only a `RuntimeError` from the first fit, remember it
  as `first_error`, and create a retry with prior 0.01. Other exception types
  are not hidden by this retry.
- **Lines 25–32:** Fit `retry` using seed `RANDOM_SEED + 1`; if successful,
  assign that fitted instance to `model`.
- **Lines 33–37:** If the retry raises `RuntimeError`, raise a new error
  containing both failures instead of returning a fabricated forecast.
- **Line 38:** Create `future`, containing only `ds` values from `index`.
- **Line 39:** Predict `yhat` for those future dates and return a numeric array.

`Prophet.fit` is given only the training DataFrame (`ds` means datestamp and `y`
means observed target). The `future` DataFrame contains dates but no actual test
values. pandas builds both frames; Prophet estimates and predicts; NumPy converts
the `yhat` Series to a plain numeric array for the shared evaluator.

The common evaluation cell clips negative values, verifies the prediction shape,
and computes metrics. See [Shared notebook workflow](shared_workflow.md).

## What the retry means

The retry is a numerical-stability fallback, not a second model selected by test
accuracy. It changes the changepoint prior and seed only after a fitting
`RuntimeError`. The test targets remain unused during both fit attempts.

