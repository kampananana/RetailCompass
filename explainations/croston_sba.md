# Croston SBA notebook explanation

Notebook: [`07_croston_sba.ipynb`](../notebooks/07_croston_sba.ipynb)

## What this model does

Croston SBA is designed for intermittent demand: it separately smooths positive
demand sizes and the intervals between positive events, then estimates a demand
rate. It returns a constant rate for every test period.

## Formal definition and variables

Croston SBA is for non-negative intermittent demand, where many periods have
zero demand and positive amounts occur irregularly. It keeps two smoothed
quantities: positive demand size \(z\), and the interval \(p\) between positive
demand events. With smoothing factor \(\alpha=0.1\), each later positive event
with size \(x\) and interval \(q\) updates them as:

\[
z \leftarrow z+\alpha(x-z), \qquad
p \leftarrow p+\alpha(q-p)
\]

Zero-demand periods increase the interval counter but do not update the smoothed
size or interval until the next positive event. The final SBA forecast per
period is:

\[
\hat{y} = \max\left((1-\alpha/2)\frac{z}{p},\,0\right)
\]

The factor \(1-\alpha/2\) is the Syntetos-Boylan bias adjustment to Croston's
estimated rate. It forecasts an average rate, not the date or size of the next
individual sale.

| Variable | Meaning and where it comes from |
|---|---|
| `train` | Training Series supplied by code cell 8 as `evaluation_train`. |
| `index` | Future holdout dates. The function uses only `len(index)` to repeat the final rate; it does not use dates. |
| `frequency` | Passed by the runner, then discarded because this implementation uses the same update equations at all frequencies. |
| `demand` | Float NumPy array copied from the training Series. |
| `positive_positions` | Zero-based indices where `demand > 0`; if empty, the function returns a zero vector of forecast length. |
| `alpha` | Fixed smoothing factor `0.1`. It is a hard-coded local constant, not selected from validation data. |
| `first` | Index of the first positive observation. |
| `smoothed_size` | Starts at the first positive amount; at later events it is exponentially updated toward the new positive amount. |
| `smoothed_interval` | Starts at `first + 1` periods from the beginning of the training series to the first positive event; later it is updated toward the observed gap `interval`. |
| `interval` | Counter for periods since the last positive event, including the current positive period when an event occurs. It resets to 1 after an update and increases by 1 for each zero. |
| `forecast` | Final non-negative bias-adjusted rate; `np.repeat` returns that same rate for every future index entry. |

The implementation is `forecast_croston_sba` in code cell 7, lines 1–21.
The evaluation runner passes the fixed training partition and future index in
code cell 8. `forecast_values` receives the returned vector; after common
validation and clipping, `prediction`, `metrics`, and `prediction_table` are
created in that same runner. See the [shared variable flow](shared_workflow.md#where-the-forecast-variables-are-defined).

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Line 1:** Declare the model function and typed inputs.
- **Line 2:** Discard `frequency`; no frequency-specific parameter is used.
- **Line 3:** Convert the training values to the local NumPy array `demand`.
- **Line 4:** Store zero-based positions of positive values in
  `positive_positions`.
- **Lines 5–6:** Return zeros for the requested horizon if training contains no
  positive demand; there is no event size or interval to estimate.
- **Line 8:** Set the fixed smoothing parameter `alpha = 0.1`.
- **Lines 9–12:** Initialize `first`, `smoothed_size`, `smoothed_interval`, and
  the elapsed-period counter `interval`.
- **Line 13:** Iterate over demand values after the first positive event.
- **Lines 14–17:** On a positive event, update smoothed size and interval using
  exponential smoothing, then reset `interval` to 1.
- **Lines 18–19:** On a zero period, increment `interval`; neither smoothed
  estimate changes at that point.
- **Line 20:** Compute the final SBA-adjusted rate and floor it at zero.
- **Line 21:** Repeat that one rate `len(index)` times and return the forecast
  array.

Croston SBA is implemented in the notebook rather than provided by a third-party
forecasting package. pandas supplies the training Series; NumPy finds positive
periods, stores the demand array, and repeats the final rate across the requested
test dates. This function sees one training block and returns one fixed-rate
forecast path.

The model only sees training periods. The common workflow guide explains how
predictions are aligned, evaluated, and saved.

## Interpretation and caveat

The output is a rate per period, not an event date or a prediction of which
period will contain a sale. Because missing dates in this dataset are zero-filled,
the number and spacing of zero values strongly affect the estimated interval.
Validate the underlying no-records-equals-zero assumption before interpreting
this model operationally.

