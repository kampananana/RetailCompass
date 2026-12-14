# ARIMA notebook explanation

Notebook: [`03_arima.ipynb`](../notebooks/03_arima.ipynb)

## What this model does

The notebook fits a fixed ARIMA(1,1,1) model to the training series and requests a
multi-step forecast for the complete test block. The order is a benchmark choice;
the notebook does not search for a better order using test data.

## Formal definition and variables

ARIMA is an autoregressive integrated moving-average model. This notebook fixes
the order at \((p,d,q)=(1,1,1)\). Conceptually, it first differences the observed
series once,
\(\Delta y_t = y_t-y_{t-1}\), then models that change using one lag of the
change and one lag of the model innovation:

\[
\Delta y_t = \phi_1 \Delta y_{t-1} + \varepsilon_t
             + \theta_1 \varepsilon_{t-1}
\]

Here \(\phi_1\) and \(\theta_1\) are estimated from the training data, and
\(\varepsilon_t\) is the unexplained innovation. This equation describes the
model structure; statsmodels performs the likelihood estimation and forecast
calculation. No seasonal order or external predictor is supplied. With
integration order \(d=1\), statsmodels' default trend behavior does not add an
explicit constant trend term in this specification.

| Variable | Meaning and where it comes from |
|---|---|
| `ARIMA` | Class imported from `statsmodels.tsa.arima.model` at code cell 7, line 1. |
| `train` | Training Series passed to `forecast_arima`; code cell 8 passes `evaluation_train`, which ends before the holdout. |
| `index` | Future test dates. ARIMA uses `len(index)` as its forecast-step count; it does not use date features. |
| `frequency` | Passed by the runner, then explicitly discarded. The fixed non-seasonal order is the same at every evaluated frequency. |
| `order=(1, 1, 1)` | The literal model configuration: \(p=1\) AR lag, \(d=1\) difference, \(q=1\) MA error lag. These are configuration values, not variables estimated as 1. |
| `fitted` | Local result object returned by `.fit()`. It contains estimated parameters and the forecasting interface. |
| `steps=len(index)` | Number of future periods requested. |
| returned array | `fitted.forecast(...)` is converted to a float NumPy array for the shared runner. |

The model definition is code cell 7, lines 1–5. Shared variables that prepare
its input are defined earlier: `cleaned` and the exploratory `series` are in
code cell 4; the evaluation loop creates `evaluation_series`,
`evaluation_train`, and `evaluation_test` in code cell 8. The actual holdout
values are not passed into `forecast_arima`. See the [shared variable flow](shared_workflow.md#where-the-forecast-variables-are-defined).

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Line 1:** Import `ARIMA` from statsmodels. This is the model estimator, not
  the data-cleaning or scoring code.
- **Line 2:** Define the function and its three inputs: `train`, future date
  `index`, and `frequency`.
- **Line 3:** Discard `frequency`; the model is non-seasonal and has one fixed
  order at every frequency.
- **Line 4:** Convert `train` to float, construct the fixed ARIMA order, then
  call `.fit()` on training values only. The returned fitted result is assigned
  to the local variable `fitted`.
- **Line 5:** Request `len(index)` forecasts from `fitted`; convert statsmodels'
  result to a float NumPy array. Dates are attached later by code cell 8.

The package roles are therefore: pandas for the time-indexed input, statsmodels
for ARIMA estimation/forecasting, and NumPy for a consistent result shape. The
shared `forecast_arima` cell does not use a rolling-origin loop.

The shared runner validates length and finite values, clips negative forecasts to
zero, and scores only after predictions are complete. See
[Shared notebook workflow](shared_workflow.md).

## Reading the order

- `p=1`: one autoregressive lag.
- `d=1`: first differencing is used to represent changes rather than directly
  modeling the original level.
- `q=1`: one moving-average error term.

The order is not automatically optimal. For weak or highly seasonal daily data,
ARIMA(1,1,1) may underfit patterns. Compare it with Seasonal Naive, SARIMA, and
the other model results on the same holdout.

