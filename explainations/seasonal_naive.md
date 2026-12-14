# Seasonal Naive notebook explanation

Notebook: [`02_seasonal_naive.ipynb`](../notebooks/02_seasonal_naive.ipynb)

## What this model does

Seasonal Naive predicts each period by copying the value one full seasonal cycle
earlier. For a forecast longer than one cycle, it uses its own earlier forecast
values to extend that repeating pattern.

## Formal definition and variables

Let \(m\) be the number of periods in one seasonal cycle. For the first cycle
ahead, the forecast repeats the matching training value. For later cycles, it
repeats the model's own forecast from \(m\) steps earlier:

\[
\hat{y}_{T+h} =
\begin{cases}
y_{T+h-m}, & 1 \le h \le m \\
\hat{y}_{T+h-m}, & h > m
\end{cases}
\]

The cycle length is selected by `frequency`: daily \(m=7\), weekly \(m=52\),
monthly \(m=12\), quarterly \(m=4\), and yearly \(m=1\). These values are
configured in code cell 1 as `DAILY_SEASONAL_PERIOD`,
`WEEKLY_SEASONAL_PERIOD`, `MONTHLY_SEASONAL_PERIOD`,
`QUARTERLY_SEASONAL_PERIOD`, and `YEARLY_SEASONAL_PERIOD`. The yearly value is
defined, but yearly is not in `FORECAST_FREQUENCIES` and is not run by the model
evaluation loop.

| Variable | Meaning and where it comes from |
|---|---|
| `train` | Training Series passed by code cell 8 as `evaluation_train`; its values initialize the seasonal history. |
| `index` | Future test dates passed as `evaluation_test.index`. The function iterates over it to create exactly that many forecasts; it does not use the individual date values. |
| `frequency` | Selects the cycle length in the dictionary assigned to `period`. An unsupported value raises a `KeyError` rather than silently selecting a different cycle. |
| `period` | The selected cycle length \(m\), in observations of the current aggregation frequency, not always days. |
| `history` | A new Python list made from `train.astype(float)`. It begins with training values and is extended only with forecasts. |
| `predictions` | A list that accumulates the returned forecasts in chronological order. |
| `history[-period]` | The value from exactly one cycle earlier relative to the next position; it can be an original training value or an earlier prediction. |

The function is in code cell 7, lines 1–18. `train`, `index`, and
`frequency` are function inputs; the code cell 8 runner supplies the first and
second from the fixed split and passes `evaluation_frequency` as the third.
`prediction`, `metrics`, and `prediction_table` are created after the model
returns in code cell 8; they are evaluation outputs, not model parameters. See
the [shared variable flow](shared_workflow.md#where-the-forecast-variables-are-defined).

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Lines 1–5:** Declare the function and its inputs. The type hints specify a
  pandas training Series, a pandas date index, a frequency string, and a NumPy
  result array.
- **Lines 6–12:** Map the frequency string to a cycle length. The seasonal
  constants used here are defined in code cell 1.
- **Line 13:** Copy training values to a new float list called `history`; the
  source `train` Series is not mutated.
- **Line 14:** Initialize `predictions`, the list that will be returned.
- **Line 15:** Run once for each item in `index`; the loop variable is `_`
  because the timestamp itself is not used.
- **Line 16:** Read `history[-period]`, the latest available value from one full
  cycle earlier, and append it to `predictions`.
- **Line 17:** Append the new prediction to `history`. This is what allows
  horizons longer than one cycle while keeping test actuals out of the model.
- **Line 18:** Convert the list to a float NumPy array for the common runner.

## Package roles in this model

This model is implemented directly rather than imported from a forecasting
library. pandas supplies the training Series and its numeric conversion;
`tolist()` makes a mutable history so each generated prediction can be appended.
NumPy's `asarray` converts the final list back to the consistent array format
expected by the shared evaluator.

For the common data preparation and evaluation cells, see
[Shared notebook workflow](shared_workflow.md).

## Limitations

Seasonal Naive assumes the selected cycle repeats. The 52-week seasonal period is
weakly supported by only about two years of source data; yearly has only two total
periods, leaving one for training and one for testing at 70/30. See
[Questions and glossary](questions_and_glossary.md) for frequency and minimum-history
details.

