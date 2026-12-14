# Naive notebook explanation

Notebook: [`01_naive.ipynb`](../notebooks/01_naive.ipynb)

## What this model does

The Naive forecast is a persistence baseline: every forecast period receives the
last observed value from the training partition. It does not learn a trend,
seasonality, weekday pattern, or explanatory relationship. Its simplicity makes
it useful as a benchmark for the more complex models.

## Formal definition and variables

For training observations \(y_1,\ldots,y_T\), the forecast at every future
horizon \(h=1,\ldots,H\) is:

\[
\hat{y}_{T+h}=y_T
\]

In plain language, the model assumes the most recent training-period demand
continues unchanged. It estimates no coefficients and does not inspect the
calendar date.

| Variable | Meaning and where it comes from |
|---|---|
| `train` | The training `pandas.Series` passed to `forecast_naive` in code cell 7. In code cell 8, `evaluation_train` is passed as this argument after `chronological_split` splits `evaluation_series`. |
| `index` | The future `DatetimeIndex` passed to the function. Code cell 8 supplies `evaluation_test.index`; the model uses its length, not its date values. |
| `frequency` | The frequency string passed by code cell 8. The function explicitly discards it with `del frequency`, because the formula is identical for every aggregation frequency. |
| `train.iloc[-1]` | The last observed training value \(y_T\). It is converted to a Python float before being repeated. |
| `len(index)` | The number of future periods \(H\), so the output has one forecast per test date. |
| returned `np.ndarray` | The unindexed numeric forecast vector. Code cell 8 wraps it in a dated `prediction` Series after validating its length and values. |

**Where the model is defined and run:** the complete model is
`forecast_naive` in code cell 7, lines 1–3. The configuration and data
preparation are shared with the other model notebooks: code cell 1 defines
`FORECAST_FREQUENCIES` and `TRAIN_SHARE`; code cell 2 defines
`prepare_series` and `chronological_split`; code cell 8 creates
`evaluation_train` and passes it with `evaluation_test.index` to the model. The
shared guide's [variable flow](shared_workflow.md#where-the-forecast-variables-are-defined)
explains the later result variables.

For example, if the final training value is 38 units and the holdout has three
dates, `forecast_naive` returns `[38, 38, 38]`. The model function does not
receive the actual values for those three dates.

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Line 1:** Define `forecast_naive(train, index, frequency)`. `train` is the
  chronological training Series; `index` identifies the requested future dates;
  `frequency` is the runner's frequency label. `-> np.ndarray` documents the
  returned type, not a pandas object with dates attached.
- **Line 2:** `del frequency` explicitly marks the argument as unused. It has no
  effect on model fitting or predictions.
- **Line 3:** `train.iloc[-1]` selects the last training observation,
  `float(...)` converts it to a scalar, and `np.repeat(..., len(index))` creates
  exactly \(H\) copies. No test target is an argument to this function.

## Package roles in this model

There is no separate Naive forecasting package. The model is implemented in three
lines using the shared `pandas.Series` input and `numpy.repeat` to create the
constant forecast vector. NumPy gives the evaluation code a numeric array with
exactly one value per requested test date.

For the shared cleaning, split, evaluation, plots, and saved results, see
[Shared notebook workflow](shared_workflow.md). Metric and leakage questions are
answered in [Questions and glossary](questions_and_glossary.md).

## How to interpret it

If other models do not improve on this baseline under the same test split, their
extra complexity has not yet demonstrated value on this dataset. A high error
does not identify the cause by itself; inspect the actual/forecast and residual
plots and verify the zero-fill assumption.

