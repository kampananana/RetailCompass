# SARIMA notebook explanation

Notebook: [`04_sarima.ipynb`](../notebooks/04_sarima.ipynb)

## What this model does

SARIMA extends ARIMA with seasonal differencing and seasonal autoregressive and
moving-average terms. Its non-seasonal order is fixed at (1,1,1); the seasonal
period changes with the selected frequency.

## Formal definition and variables

The model is seasonal ARIMA, commonly written
SARIMA\((p,d,q)(P,D,Q)_m\). This notebook fixes the non-seasonal order to
\((1,1,1)\) and the seasonal order to \((1,1,1)_m\):

- \(p=1\): one non-seasonal autoregressive term.
- \(d=1\): one ordinary difference.
- \(q=1\): one non-seasonal moving-average innovation term.
- \(P=1,D=1,Q=1\): one seasonal AR term, one seasonal difference, and one
  seasonal MA term.
- \(m\): observations per cycle, selected from the frequency.

In backshift notation, the structural form is
\(\phi(B)\Phi(B^m)(1-B)(1-B^m)y_t =
\theta(B)\Theta(B^m)\varepsilon_t\), where \(B\) shifts a series back one
observation, \(\phi,\theta\) describe non-seasonal terms, and \(\Phi,\Theta\)
describe seasonal terms. Statsmodels estimates the coefficients; the notebook
does not manually set them or add external regressors.

| Variable | Meaning and where it comes from |
|---|---|
| `SARIMAX` | Imported in code cell 7, line 1 from statsmodels' state-space module; this implementation is used to fit and forecast the seasonal ARIMA model. |
| `train` | The training Series supplied by code cell 8 as `evaluation_train`. |
| `index` | Future test dates supplied by the runner. Only `len(index)` is used when requesting a forecast; dates themselves are not regressors. |
| `frequency` | Selects `period`, the seasonal length. Code cell 1 defines 7 daily, 52 weekly, 12 monthly, 4 quarterly, and 1 yearly. |
| `order=(1,1,1)` | Literal non-seasonal \(p,d,q\) configuration. |
| `seasonal_order=(1,1,1,period)` | Literal \(P,D,Q,m\) configuration; only `period` varies with frequency. |
| `model` | Configured `SARIMAX` estimator before fitting. It receives only `train.astype(float)` and no `exog` argument. |
| `fitted` | Fitted result returned by `model.fit(disp=False, maxiter=200)`. |
| `predicted_mean` | Point forecast from `fitted.get_forecast(...).predicted_mean`; the output is converted to a NumPy array. |

The full definition is in code cell 7, lines 1–21. In code cell 8, the
frequency loop creates `evaluation_train` from a fixed chronological split and
passes it with `evaluation_test.index`. The test targets are used only after
the model returns. The model's input/result variable flow is described in the
[shared workflow guide](shared_workflow.md#where-the-forecast-variables-are-defined).

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Line 1:** Import `SARIMAX` from statsmodels' state-space time-series module.
  SARIMAX is the fitting/forecasting implementation used here for seasonal ARIMA;
  the notebook does not pass external regressors.
- **Line 2:** Declare `forecast_sarima(train, index, frequency)`.
- **Lines 3–9:** Choose the seasonal period. These constants are defined in code
  cell 1; `period` is measured in observations at the current frequency.
- **Lines 10–16:** Construct the local `model`. The two order tuples specify the
  model structure. `enforce_stationarity=False` and
  `enforce_invertibility=False` disable those parameter constraints during
  estimation; they do not prove the fitted process is stable or accurate.
- **Line 17:** Fit only on `train.astype(float)`, suppressing optimizer progress
  and setting a 200-iteration cap. The fitted result is named `fitted`.
- **Lines 18–21:** Request `len(index)` steps, select the result's
  `predicted_mean`, cast it to float, and return it as an array.

pandas provides the training time series, statsmodels estimates SARIMAX, and NumPy
normalizes the returned forecast. The notebook performs this fit once per
frequency on its fixed training block; it does not roll the test origin forward.

For shared input cleaning, test split, validation, and plots, see
[Shared notebook workflow](shared_workflow.md).

## Important limitations

Seasonal differencing consumes historical observations. Weekly seasonality uses
52 periods but the source covers only about two years. Quarterly training
has seven periods versus the lab's reference minimum of eight, with only one test
period; yearly has only one
training period. The notebook warns when below that reference and may still fail
for an individual model. A visible failure is preferable to a success-shaped
fallback.

