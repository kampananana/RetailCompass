# Random Forest notebook explanation

Notebook: [`06_random_forest.ipynb`](../notebooks/06_random_forest.ipynb)

## What this model does

Random Forest learns a relationship between recent target lags/calendar features
and the next observed training value. It then predicts one future step at a time,
feeding each of its own predictions into the next step.

## Model definition, features, and variables

The model turns the training series into supervised examples. For each eligible
training position \(t\), `_forest_features` calculates a feature vector
\(x_t\) only from observations before \(t\), and `targets` stores the value
\(y_t\). A `RandomForestRegressor` learns a nonlinear mapping
\(f(x_t)\rightarrow y_t\) by averaging predictions from 250 decision trees.
There is no one closed-form time-series equation: the learned mapping is the
ensemble of fitted trees.

The exact feature names returned by `_forest_features` are:

| Feature | Definition |
|---|---|
| `lag_1`, `lag_2`, `lag_3` | The most recent one, two, and three prior target values in `history`. |
| `mean_3` | Arithmetic mean of the last three values in `history`. |
| `month_sin`, `month_cos` | Sine and cosine encoding of `date.month - 1` on a 12-month cycle: \(\sin(2\pi(m-1)/12)\), \(\cos(2\pi(m-1)/12)\). They are included at every frequency. |
| `lag_7`, `mean_7` | Daily-only seventh prior value and mean of the last seven values. |
| `weekday_sin`, `weekday_cos` | Daily-only sine/cosine encoding of `date.dayofweek` on a seven-day cycle; pandas uses Monday=0 through Sunday=6. |

| Variable | Meaning and where it is used |
|---|---|
| `history` in `_forest_features` | Ordered numeric values strictly before the feature's target period. It is converted to NumPy `values`. |
| `date` in `_forest_features` | Timestamp for the period being predicted; supplies month and, for daily data, weekday features. |
| `frequency` in `_forest_features` | Controls whether daily-only lag and weekday features are added. |
| `minimum_lags` | Seven for daily data (`DAILY_SEASONAL_PERIOD` from code cell 1), otherwise three. It is the first position for which a training example is built. |
| `feature_rows`, `targets` | Training matrix rows and their corresponding current-period target values. For each `position`, history is `train.iloc[:position]`, so that row's own target is excluded from its features. |
| `model` | `RandomForestRegressor` configured with 250 trees, leaf minimum 2, all features eligible at each split, shared `RANDOM_SEED`, and `n_jobs=-1`. It is fitted once on the training examples. The constructor leaves other scikit-learn settings at their defaults, including bootstrap sampling and squared-error regression. |
| `index` | Future holdout dates. Here dates are used both to determine how many predictions to make and to build calendar features. |
| `history`, `predictions` in the forecast loop | A new history begins with all training values. Each prediction is appended to both lists in sequence; later horizon features therefore use prior predictions, not hidden test actuals. |

`_forest_features` and `forecast_random_forest` are in code cell 7, lines
1–51. Code cell 8 supplies `evaluation_train` and `evaluation_test.index`;
the variables that build those inputs and receive the outputs are listed in
the [shared variable flow](shared_workflow.md#where-the-forecast-variables-are-defined).

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

### `_forest_features`, lines 1–19

- **Line 1:** Import `RandomForestRegressor` from scikit-learn's ensemble module.
  scikit-learn is the installed package name; `sklearn` is its Python import
  namespace. The estimator trains many decision trees and averages their
  regression predictions.
- **Line 2:** Define `_forest_features(history, date, frequency)`.
- **Line 3:** Convert the ordered history to a float NumPy array named `values`.
- **Lines 4–11:** Create the base feature dictionary. `values[-1]`, `[-2]`,
  and `[-3]` are prior observations; `values[-3:].mean()` averages the most
  recent three. The month sine/cosine pair encodes cyclic position so December
  and January are adjacent on the encoded circle.
- **Lines 12–18:** For daily frequency only, add `lag_7`, `mean_7`, and weekday
  sine/cosine features. Weekly/monthly/quarterly inputs do not receive these
  daily-specific keys.
- **Line 19:** Return the dictionary; its keys are the columns used by
  scikit-learn.

### `forecast_random_forest`, lines 20–51

- **Lines 20–24:** Declare the function inputs and return type.
- **Line 25:** Set `minimum_lags` to seven for daily data and three otherwise.
- **Lines 26–27:** Initialize the supervised feature matrix rows and target
  values.
- **Lines 28–33:** For each training `position`, build history from
  `train.iloc[:position]`, create features for the target timestamp at that
  position, and append the current training value to `targets`. The target is
  never part of its own feature history.
- **Lines 35–41:** Configure 250 trees, a minimum leaf of two examples, all
  features considered at each split, the fixed `RANDOM_SEED`, and parallel
  execution. `random_state` makes randomized tree construction repeatable;
  `n_jobs=-1` asks scikit-learn to use available cores. Other constructor
  arguments use the installed scikit-learn defaults, including bootstrap
  sampling and squared-error regression.
- **Line 42:** Fit one forest to the accumulated training feature rows and
  targets. `pd.DataFrame(feature_rows)` supplies named feature columns.
- **Lines 44–45:** Initialize future recursive `history` from the full training
  series and create the result list.
- **Line 46:** Loop through the requested dates in chronological order.
- **Line 47:** Build a one-row feature DataFrame using current history and that
  future date.
- **Line 48:** Predict one value and floor it at zero.
- **Lines 49–50:** Save that prediction and append it to history, making it
  available as a lag for the next horizon.
- **Line 51:** Return all forecast values as a NumPy array.

The division of package work is: pandas stores dated training values and creates
the estimator's feature tables; NumPy calculates numeric lag/calendar features
and standardizes the output array; scikit-learn trains and calls the random
forest. The model is fitted once per frequency on the training split, not once
per rolling test origin.

## Forecast interpretation

The model is trained once, not retrained on each test actual. It uses its own
previous predictions as lags across the test horizon. Long recursive horizons
can accumulate error; this is one reason to inspect both the forecast path and
the residual diagnostics.

