# Questions and glossary

## What is the target?

The target is `units_sold`, summed across all source rows within each selected
calendar period. These notebooks do not forecast per store or product; those
dimensions are not part of this target series.

## Why are dates with no rows filled with zero?

That is the lab's explicit assumption for the copied dataset. A missing row does
not prove that demand was zero; it may mean no recording occurred. Zero-filling can
therefore affect model behavior and scores. The exploration notebook shows the
recorded-date series alongside the zero-filled daily calendar.

## What does 70/30 mean here?

The series is sorted in time. Daily, weekly, and monthly use the first
`int(number_of_periods * 0.70)` observations for training and the rest for one
contiguous test block. Quarterly is an explicit exception: the final quarter is
the single test point and the previous seven quarters are used for training.
Splits are chronological, not randomized. The resulting train/test sizes are
daily 508/219, weekly 72/31, monthly 16/8, and quarterly 7/1.

## Are these notebooks using rolling test origins?

No. Each model notebook uses one chronological train/test boundary per frequency.
A model receives the training values and test dates and predicts the entire test
block. Test actuals are used only afterward for scoring and charts. The separate
Flask app still has its own rolling-origin workflow.

## Is this the same as predicting the next day after every new observation?

No. That would be walk-forward evaluation, where each newly observed test actual
can be added before the next prediction. These notebook holdouts do not reveal
test actuals while forecasting. Random Forest may recursively use its *own
predictions* as future lag inputs; that is not using test actuals.

## Why might test actuals appear in a plot or table?

They are shown for evaluation after predictions have been generated. Their
appearance in a result table, saved CSV, or chart does not mean they were used to
fit the model.

## How are frequencies constructed?

- **Daily:** sum all records per normalized calendar date and fill missing dates.
- **Weekly:** sum Monday-to-Sunday weeks, omit partial first/last weeks, and fill
  missing complete weeks.
- **Monthly:** sum calendar months and fill absent months.
- **Quarterly:** sum calendar quarters and fill absent quarters.
- **Yearly:** sum calendar years and fill absent years.

For this CSV, the reproducible lengths are 727 daily, 103 weekly, 24 monthly,
8 quarterly, and 2 yearly periods.

## Why are quarterly results cautioned?

Quarterly uses seven training periods and one test period. The training history
remains below the lab's reference minimum of eight, and a one-point test cannot
measure typical out-of-sample performance. A high score may be driven by that
single quarter; it is not guaranteed to improve or generalize. The model runner
shows the warning and result, but use more historical data before drawing
conclusions.

## What do the metrics mean?

- **MAE:** average absolute miss, in units sold.
- **RMSE:** square root of mean squared error; larger misses weigh more heavily.
- **WAPE:** sum of absolute errors divided by total absolute actual units.
- **MAPE:** mean absolute percentage error over non-zero actual periods only.
- **R-squared:** reduction in squared error relative to predicting the test-set
  mean. It can be negative and is not an accuracy percentage.
- **WAPE-based accuracy / MAPE-based accuracy:** `1 - WAPE` and `1 - MAPE`.
  These complements can be negative and are not probabilities, hit rates, or
  guarantees of future performance.

If actual volume is zero, WAPE is undefined. If a period's actual value is zero,
its percentage error is omitted from MAPE.

## Why are some negative forecasts changed to zero?

Units sold cannot be negative. The notebook clips model predictions below zero
before evaluation. This is a domain constraint, not a claim that the unbounded
statistical model itself never predicts negative values.

## What does a model failure mean?

The individual model notebooks record recognized fit/data/numerical errors per
frequency and continue with the other frequencies. The comparison notebook does
the same per model and frequency. Failures appear in visible status tables; a
failure is never presented as a successful prediction. Weekly Profile is shown
as not applicable outside daily data.

## Which model is appropriate?

There is no universally best model. Compare error measures within each frequency
on the same held-out periods and inspect the forecast/residual plots. Results are
exploratory for this dataset and zero-fill assumption; they do not prove future
performance. Use more history, validated zero-sales records, and business costs
before operational use.

## Where are results written?

Every notebook writes results inside
[`notebooks/outputs/`](../notebooks/outputs/). Model notebooks save combined
four-frequency forecast and metrics files, per-frequency charts, and visible
status details for any failures or not-applicable models.

## What does the seed control?

`RANDOM_SEED = 42` makes stochastic components repeatable where supported,
including Random Forest and Prophet's first optimization attempt. Prophet retries
with seed 43 only if the first LBFGS optimization raises `RuntimeError`.

## Why does every model not have `random_state`?

`random_state` is an estimator option, not a requirement for every forecasting
method. Random Forest uses it because tree construction involves randomized
choices. Prophet accepts a seed for its optimizer. The Naive, Seasonal Naive,
Croston SBA, and Weekly Profile functions use deterministic calculations, and
the fixed statsmodels ARIMA/SARIMAX fits in these notebooks do not expose a
`random_state` setting. Setting a seed where a method has no random operation
would not change its behavior.

## Which package does each model use?

ARIMA and SARIMA use statsmodels; Prophet uses the Prophet package; Random Forest
uses scikit-learn. The Naive, Seasonal Naive, Croston SBA, and Weekly Profile
implementations are notebook-local functions built on pandas and NumPy. pandas
handles tabular/time-series preparation, NumPy handles numeric arrays and
calculations, and Matplotlib draws plots. See the shared workflow guide's
[package map](shared_workflow.md#package-map)
for import-by-import details.

