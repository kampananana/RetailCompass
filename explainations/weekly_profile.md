# Weekly Profile notebook explanation

Notebook: [`08_weekly_profile.ipynb`](../notebooks/08_weekly_profile.ipynb)

## What this model does

Weekly Profile is a daily-only method. It estimates a typical week total from
the last four complete training weeks, then distributes that total across future
dates according to weekday averages calculated from training data.

The evaluation runs daily, weekly, monthly, and quarterly splits; quarterly uses
seven training periods and one test period. Weekly Profile produces predictions
only for daily data; the other three frequencies are explicitly marked not
applicable.

## Model code cell 7 — line-by-line

- **Lines 1–5:** Define the function and its training series, forecast dates, and
  frequency inputs.
- **Lines 6–7:** Reject any frequency other than daily.
- **Lines 9–10:** Convert training dates to Monday week starts and sum units by
  training week.
- **Lines 11–13:** Keep only weeks with all seven calendar days inside the
  training boundary.
- **Lines 14–15:** Require at least four complete training weeks.
- **Line 17:** Set the expected weekly total to the mean of the last four complete
  training-week totals.
- **Line 18:** Calculate mean units for each weekday using training data.
- **Lines 19–22:** Build non-negative weekday weights for all seven days.
- **Line 23:** Allocate a result slot for every requested forecast date.
- **Line 25:** Identify the week start associated with each forecast date.
- **Line 26:** Process each distinct forecast week.
- **Line 27:** Locate the forecast dates belonging to that week.
- **Lines 28–31:** Find any training observations already in the same week. These
  can matter when a forecast index begins before a week is complete; no test
  actual is queried.
- **Line 32:** Subtract any known training-week units from the expected weekly
  total, with a lower bound of zero.
- **Lines 34–38:** Create the remaining future dates in the week.
- **Lines 39–42:** Collect the weekday weights for those future dates.
- **Lines 43–46:** Use equal weights if all weekday weights are zero; otherwise
  normalize the learned weights and map each date to its allocation.
- **Lines 47–50:** Assign the remaining weekly total to each forecast date in
  proportion to its normalized weekday weight.
- **Line 51:** Return forecasts for the requested test dates.

Weekly Profile is also implemented locally, not imported from a forecasting
package. pandas groups the training Series into weeks and weekdays; NumPy
normalizes weekday weights and stores numeric allocations. The future allocation
uses the forecast dates and training history only. It does not update the profile
with test actuals as the test period progresses.

The function makes a full forecast for the test block; the future daily actuals
are not used to re-estimate the week profile.

Line references follow the executable source cell; blank lines count. The
[shared workflow guide](shared_workflow.md) covers the common 70/30 split and
evaluation.

## Important limitation

This model is intentionally daily-only. The model notebook still runs the
daily, weekly, monthly, and quarterly evaluation workflow, but clearly marks
Weekly Profile as not applicable for weekly, monthly, and quarterly data rather
than changing the meaning of its weekday allocation.

