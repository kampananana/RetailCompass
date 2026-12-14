"""Isolated multi-horizon forecasting and rolling-origin backtesting."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX


MODEL_NAMES = (
    "Naive",
    "Seasonal Naive",
    "ARIMA",
    "SARIMA",
    "Prophet",
    "Random Forest",
)
DAILY_SEASONAL_PERIOD = 7
WEEKLY_SEASONAL_PERIOD = 52
MONTHLY_SEASONAL_PERIOD = 12
QUARTERLY_SEASONAL_PERIOD = 4
YEARLY_SEASONAL_PERIOD = 1
DAILY_MIN_TRAIN = 56
WEEKLY_MIN_TRAIN = 52
MONTHLY_MIN_TRAIN = 16
QUARTERLY_MIN_TRAIN = 8
YEARLY_MIN_TRAIN = 4
RANDOM_SEED = 42

ModelRunner = Callable[[pd.Series, pd.DatetimeIndex, str], np.ndarray]


def prepare_series(raw: pd.DataFrame, frequency: str) -> pd.Series:
    """Clean source rows and form a zero-filled series at the requested frequency."""
    required = {"date", "units_sold"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    if frequency not in {"daily", "weekly", "monthly", "quarterly", "yearly"}:
        raise ValueError("Unsupported forecast frequency.")

    clean = raw.copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
    clean["units_sold"] = pd.to_numeric(clean["units_sold"], errors="coerce")
    clean = clean.drop_duplicates().dropna(subset=["date", "units_sold"])
    clean = clean.loc[clean["units_sold"] >= 0].copy()
    if clean.empty:
        raise ValueError("No rows with valid dates and non-negative units_sold remain.")
    clean = clean.loc[:, ["date", "units_sold"]]

    if frequency == "daily":
        clean["period"] = clean["date"].dt.normalize()
        observed = clean.groupby("period")["units_sold"].sum().sort_index()
        full_index = pd.date_range(observed.index.min(), observed.index.max(), freq="D")
    elif frequency == "weekly":
        clean["period"] = clean["date"].dt.to_period("W-SUN").dt.start_time
        observed = clean.groupby("period")["units_sold"].sum().sort_index()
        full_index = pd.date_range(observed.index.min(), observed.index.max(), freq="W-MON")
        first_week_is_partial = clean["date"].min().normalize() > full_index[0]
        last_week_is_partial = (
            clean["date"].max().normalize()
            < full_index[-1] + pd.Timedelta(days=6)
        )
        if first_week_is_partial:
            full_index = full_index[1:]
        if last_week_is_partial and not full_index.empty:
            full_index = full_index[:-1]
        if full_index.empty:
            raise ValueError("At least one complete Monday-to-Sunday week is required.")
    elif frequency == "monthly":
        clean["period"] = clean["date"].dt.to_period("M")
        observed = clean.groupby("period")["units_sold"].sum().sort_index()
        full_periods = pd.period_range(observed.index.min(), observed.index.max(), freq="M")
        full_index = full_periods.to_timestamp(how="start")
        observed.index = observed.index.to_timestamp(how="start")
    elif frequency == "quarterly":
        clean["period"] = clean["date"].dt.to_period("Q")
        observed = clean.groupby("period")["units_sold"].sum().sort_index()
        full_periods = pd.period_range(observed.index.min(), observed.index.max(), freq="Q")
        full_index = full_periods.to_timestamp(how="start")
        observed.index = observed.index.to_timestamp(how="start")
    else:
        clean["period"] = clean["date"].dt.to_period("Y")
        observed = clean.groupby("period")["units_sold"].sum().sort_index()
        full_periods = pd.period_range(observed.index.min(), observed.index.max(), freq="Y")
        full_index = full_periods.to_timestamp(how="start")
        observed.index = observed.index.to_timestamp(how="start")

    series = observed.reindex(full_index, fill_value=0.0).astype(float)
    series.index = pd.DatetimeIndex(series.index)
    series.index.name = "date"
    series.name = "units_sold"
    return series


def next_index(train: pd.Series, steps: int, frequency: str) -> pd.DatetimeIndex:
    if steps < 1:
        raise ValueError("Forecast steps must be at least one.")
    if frequency == "daily":
        start = train.index[-1] + pd.Timedelta(days=1)
        return pd.date_range(start, periods=steps, freq="D")
    if frequency == "weekly":
        start = train.index[-1] + pd.Timedelta(days=7)
        return pd.date_range(start, periods=steps, freq="W-MON")
    if frequency == "monthly":
        start = train.index[-1] + pd.offsets.MonthBegin(1)
        return pd.date_range(start, periods=steps, freq="MS")
    if frequency == "quarterly":
        start = train.index[-1] + pd.offsets.QuarterBegin(startingMonth=1)
        return pd.date_range(start, periods=steps, freq="QS")
    if frequency == "yearly":
        start = train.index[-1] + pd.offsets.YearBegin(1)
        return pd.date_range(start, periods=steps, freq="YS")
    raise ValueError("Unsupported forecast frequency.")


def _naive(train: pd.Series, index: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    del frequency
    return np.repeat(float(train.iloc[-1]), len(index))


def _seasonal_naive(
    train: pd.Series,
    index: pd.DatetimeIndex,
    frequency: str,
) -> np.ndarray:
    period = {
        "daily": DAILY_SEASONAL_PERIOD,
        "weekly": WEEKLY_SEASONAL_PERIOD,
        "monthly": MONTHLY_SEASONAL_PERIOD,
        "quarterly": QUARTERLY_SEASONAL_PERIOD,
        "yearly": YEARLY_SEASONAL_PERIOD,
    }[frequency]
    history = train.astype(float).tolist()
    predictions = []
    for _ in index:
        predictions.append(float(history[-period]))
        history.append(predictions[-1])
    return np.asarray(predictions, dtype=float)


def _arima(train: pd.Series, index: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    del frequency
    fitted = ARIMA(train.astype(float), order=(1, 1, 1)).fit()
    return np.asarray(fitted.forecast(steps=len(index)), dtype=float)


def _sarima(train: pd.Series, index: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    period = {
        "daily": DAILY_SEASONAL_PERIOD,
        "weekly": WEEKLY_SEASONAL_PERIOD,
        "monthly": MONTHLY_SEASONAL_PERIOD,
        "quarterly": QUARTERLY_SEASONAL_PERIOD,
        "yearly": YEARLY_SEASONAL_PERIOD,
    }[frequency]
    model = SARIMAX(
        train.astype(float),
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, period),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=200)
    return np.asarray(
        fitted.get_forecast(steps=len(index)).predicted_mean,
        dtype=float,
    )


def _prophet(train: pd.Series, index: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    frame = pd.DataFrame({"ds": train.index, "y": train.values})
    prophet_options = {
        "weekly_seasonality": frequency == "daily",
        "daily_seasonality": False,
        "yearly_seasonality": False,
        "seasonality_mode": "additive",
        "changepoint_prior_scale": 0.05,
    }
    try:
        model = Prophet(**prophet_options)
        model.fit(
            frame,
            seed=RANDOM_SEED,
            algorithm="LBFGS",
            iter=1000,
        )
    except RuntimeError as first_error:
        retry_options = {
            **prophet_options,
            "changepoint_prior_scale": 0.01,
        }
        retry = Prophet(**retry_options)
        try:
            retry.fit(
                frame,
                seed=RANDOM_SEED + 1,
                algorithm="LBFGS",
                iter=1000,
            )
            model = retry
        except RuntimeError as retry_error:
            raise RuntimeError(
                "Prophet LBFGS optimization failed twice "
                f"(first: {first_error}; retry: {retry_error})"
            ) from retry_error
    future = pd.DataFrame({"ds": index})
    return np.asarray(model.predict(future)["yhat"], dtype=float)


def _forest_features(history: Sequence[float], date: pd.Timestamp, frequency: str) -> dict[str, float]:
    values = np.asarray(history, dtype=float)
    features = {
        "lag_1": float(values[-1]),
        "lag_2": float(values[-2]),
        "lag_3": float(values[-3]),
        "mean_3": float(values[-3:].mean()),
        "month_sin": float(np.sin(2 * np.pi * (date.month - 1) / 12)),
        "month_cos": float(np.cos(2 * np.pi * (date.month - 1) / 12)),
    }
    if frequency == "daily":
        features.update({
            "lag_7": float(values[-7]),
            "mean_7": float(values[-7:].mean()),
            "weekday_sin": float(np.sin(2 * np.pi * date.dayofweek / 7)),
            "weekday_cos": float(np.cos(2 * np.pi * date.dayofweek / 7)),
        })
    return features


def _random_forest(
    train: pd.Series,
    index: pd.DatetimeIndex,
    frequency: str,
) -> np.ndarray:
    minimum_lags = DAILY_SEASONAL_PERIOD if frequency == "daily" else 3
    feature_rows = []
    targets = []
    for position in range(minimum_lags, len(train)):
        history = train.iloc[:position].to_numpy(dtype=float)
        feature_rows.append(
            _forest_features(history, train.index[position], frequency)
        )
        targets.append(float(train.iloc[position]))

    model = RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        max_features=1.0,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(pd.DataFrame(feature_rows), targets)

    history = train.astype(float).tolist()
    predictions = []
    for date in index:
        row = pd.DataFrame([_forest_features(history, date, frequency)])
        prediction = max(float(model.predict(row)[0]), 0.0)
        predictions.append(prediction)
        history.append(prediction)
    return np.asarray(predictions, dtype=float)


def _croston_sba(train: pd.Series, index: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    del frequency
    demand = train.to_numpy(dtype=float)
    positive_positions = np.flatnonzero(demand > 0)
    if positive_positions.size == 0:
        return np.zeros(len(index), dtype=float)

    alpha = 0.1
    first = int(positive_positions[0])
    smoothed_size = float(demand[first])
    smoothed_interval = float(first + 1)
    interval = 1.0
    for value in demand[first + 1:]:
        if value > 0:
            smoothed_size += alpha * (float(value) - smoothed_size)
            smoothed_interval += alpha * (interval - smoothed_interval)
            interval = 1.0
        else:
            interval += 1.0
    forecast = max((1.0 - alpha / 2.0) * smoothed_size / smoothed_interval, 0.0)
    return np.repeat(forecast, len(index))


def _weekly_profile(
    train: pd.Series,
    index: pd.DatetimeIndex,
    frequency: str,
) -> np.ndarray:
    if frequency != "daily":
        raise ValueError("Weekly Profile is available only for daily forecasts.")

    week_starts = train.index.to_period("W-SUN").start_time
    weekly_totals = train.groupby(week_starts).sum()
    complete_weeks = weekly_totals.loc[
        weekly_totals.index + pd.Timedelta(days=6) <= train.index[-1]
    ]
    if len(complete_weeks) < 4:
        raise ValueError("Weekly Profile requires at least four complete training weeks.")

    weekly_level = float(complete_weeks.tail(4).mean())
    weekday_means = train.groupby(train.index.dayofweek).mean()
    weekday_weights = {
        day: max(float(weekday_means.get(day, 0.0)), 0.0)
        for day in range(7)
    }
    predictions = np.zeros(len(index), dtype=float)

    forecast_week_starts = index.to_period("W-SUN").start_time
    for week_start in forecast_week_starts.unique():
        target_positions = np.flatnonzero(forecast_week_starts == week_start)
        observed_in_week = train.loc[
            (train.index >= week_start)
            & (train.index < week_start + pd.Timedelta(days=7))
        ]
        remaining_week_total = max(weekly_level - float(observed_in_week.sum()), 0.0)

        future_days = pd.date_range(
            max(index[0], week_start),
            week_start + pd.Timedelta(days=6),
            freq="D",
        )
        all_weights = np.asarray(
            [weekday_weights[day] for day in future_days.dayofweek],
            dtype=float,
        )
        if all_weights.sum() <= 0:
            all_weights = np.ones(len(future_days), dtype=float)
        all_weights /= all_weights.sum()
        weight_by_date = dict(zip(future_days, all_weights))
        for position in target_positions:
            predictions[position] = (
                remaining_week_total * weight_by_date[index[position]]
            )
    return predictions


MODEL_RUNNERS: dict[str, ModelRunner] = {
    "Naive": _naive,
    "Seasonal Naive": _seasonal_naive,
    "ARIMA": _arima,
    "SARIMA": _sarima,
    "Prophet": _prophet,
    "Random Forest": _random_forest,
    "Croston SBA": _croston_sba,
    "Weekly Profile": _weekly_profile,
}

def model_names_for_frequency(frequency: str) -> tuple[str, ...]:
    if frequency not in {"daily", "weekly", "monthly", "quarterly", "yearly"}:
        raise ValueError("Unsupported forecast frequency.")

    return MODEL_NAMES

def forecast_all(
    train: pd.Series,
    steps: int,
    frequency: str,
    model_names: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Forecast each requested step and report model-level failures explicitly."""
    index = next_index(train, steps, frequency)
    names = (
        tuple(model_names)
        if model_names is not None
        else model_names_for_frequency(frequency)
    )
    unknown = set(names).difference(MODEL_RUNNERS)
    if unknown:
        raise ValueError(f"Unknown models requested: {sorted(unknown)}")

    forecasts: dict[str, np.ndarray] = {}
    failures: list[dict[str, str]] = []
    for name in names:
        try:
            values = np.maximum(
                np.asarray(MODEL_RUNNERS[name](train, index, frequency), dtype=float),
                0.0,
            )
            if len(values) != steps or not np.isfinite(values).all():
                raise ValueError("Model returned the wrong number of finite forecasts.")
            forecasts[name] = values
        except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
            failures.append({
                "model": name,
                "error": f"{type(exc).__name__}: {exc}",
            })
    return pd.DataFrame(forecasts, index=index), failures


def minimum_training_size(frequency: str) -> int:
    if frequency == "daily":
        return DAILY_MIN_TRAIN
    if frequency == "weekly":
        return WEEKLY_MIN_TRAIN
    if frequency == "monthly":
        return MONTHLY_MIN_TRAIN
    if frequency == "quarterly":
        return QUARTERLY_MIN_TRAIN
    if frequency == "yearly":
        return YEARLY_MIN_TRAIN
    raise ValueError("Unsupported forecast frequency.")


def rolling_origin_positions(
    observations: int,
    horizon: int,
    minimum_train: int,
    max_origins: int,
) -> np.ndarray:
    if horizon < 1:
        raise ValueError("Horizon must be at least one.")
    if max_origins < 1:
        raise ValueError("At least one rolling origin is required.")
    available = np.arange(minimum_train, observations - horizon + 1)
    if available.size == 0:
        raise ValueError(
            f"Not enough observations for this horizon. Need at least "
            f"{minimum_train + horizon} periods; received {observations}."
        )
    if available.size <= max_origins:
        return available
    selection = np.linspace(0, available.size - 1, num=max_origins, dtype=int)
    return available[selection]


def _score(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    errors = np.abs(actual - predicted)
    actual_volume = float(np.abs(actual).sum())
    nonzero = actual != 0
    wape = float(errors.sum() / actual_volume) if actual_volume > 0 else float("nan")
    mape = (
        float(np.mean(errors[nonzero] / np.abs(actual[nonzero])))
        if nonzero.any()
        else float("nan")
    )
    return {
        "Forecast points": int(len(actual)),
        "MAE": float(errors.mean()),
        "RMSE": float(np.sqrt(np.mean(np.square(actual - predicted)))),
        "WAPE": wape,
        "WAPE-based accuracy": 1.0 - wape,
        "MAPE": mape,
        "MAPE-based accuracy": 1.0 - mape,
        "MAPE points": int(nonzero.sum()),
    }


def run_backtest(
    series: pd.Series,
    horizon: int,
    frequency: str,
    max_origins: int = 5,
    model_names: Sequence[str] | None = None,
) -> dict[str, object]:
    """Evaluate fixed-origin forecasts at several expanding-window origins."""
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError("The time series index must be unique and chronological.")
    if series.isna().any() or not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("The time series must contain only finite, non-missing values.")
    if (series.to_numpy(dtype=float) < 0).any():
        raise ValueError("Sales values must be non-negative.")

    origins = rolling_origin_positions(
        len(series),
        horizon,
        minimum_training_size(frequency),
        max_origins,
    )
    forecast_rows: list[dict[str, object]] = []
    failure_rows: list[dict[str, str]] = []
    latest_forecast = pd.DataFrame()
    latest_origin = int(origins[-1])

    for origin in origins:
        train = series.iloc[:origin]
        actual = series.iloc[origin:origin + horizon]
        candidate_forecasts, failures = forecast_all(
            train,
            horizon,
            frequency,
            model_names=model_names,
        )
        for failure in failures:
            failure_rows.append({
                **failure,
                "origin": str(train.index[-1].date()),
            })
        if int(origin) == latest_origin:
            latest_forecast = candidate_forecasts.copy()

        for model in candidate_forecasts.columns:
            for lead, (target_date, actual_value, predicted_value) in enumerate(
                zip(actual.index, actual.to_numpy(), candidate_forecasts[model].to_numpy()),
                start=1,
            ):
                forecast_rows.append({
                    "Model": model,
                    "Origin date": train.index[-1],
                    "Target date": target_date,
                    "Lead": lead,
                    "Actual": float(actual_value),
                    "Forecast": float(predicted_value),
                })

    forecasts = pd.DataFrame(forecast_rows)
    if forecasts.empty:
        details = "; ".join(
            f"{row['model']} at {row['origin']}: {row['error']}"
            for row in failure_rows
        )
        raise RuntimeError(f"No model produced a valid forecast. {details}")

    summary_rows = []
    for model, group in forecasts.groupby("Model", sort=False):
        scores = _score(
            group["Actual"].to_numpy(dtype=float),
            group["Forecast"].to_numpy(dtype=float),
        )
        summary_rows.append({
            "Model": model,
            **scores,
            "Successful origins": int(group["Origin date"].nunique()),
        })
    summary = pd.DataFrame(summary_rows)

    lead_rows = []
    for (model, lead), group in forecasts.groupby(["Model", "Lead"], sort=False):
        lead_rows.append({
            "Model": model,
            "Lead": int(lead),
            **_score(
                group["Actual"].to_numpy(dtype=float),
                group["Forecast"].to_numpy(dtype=float),
            ),
        })
    by_lead = pd.DataFrame(lead_rows)
    latest_actual = series.iloc[latest_origin:latest_origin + horizon]
    latest_rows = []
    for date, actual_value in latest_actual.items():
        row: dict[str, object] = {
            "Date": date,
            "Actual": float(actual_value),
        }
        for model in latest_forecast.columns:
            row[model] = float(latest_forecast.loc[date, model])
        latest_rows.append(row)

    return {
        "summary": summary,
        "by_lead": by_lead,
        "forecasts": forecasts,
        "failures": failure_rows,
        "origins": [str(series.index[position - 1].date()) for position in origins],
        "latest_forecast": pd.DataFrame(latest_rows),
        "frequency": frequency,
        "horizon": horizon,
    }


def auto_select_prior_only(
    forecasts: pd.DataFrame,
    metric: str = "WAPE",
) -> dict[str, object]:
    """Select per origin using only earlier forecasts whose actuals are already known."""
    if metric not in {"WAPE", "MAPE", "MAE"}:
        raise ValueError("Selection metric must be WAPE, MAPE, or MAE.")
    required = {"Model", "Origin date", "Target date", "Actual", "Forecast"}
    missing = required.difference(forecasts.columns)
    if missing:
        raise ValueError(f"Forecast results are missing columns: {sorted(missing)}")
    if forecasts.empty:
        return {
            "available": False,
            "reason": "No forecast rows are available for model selection.",
            "selections": pd.DataFrame(),
            "summary": None,
            "warmup_count": 0,
        }

    records = forecasts.copy()
    records["Origin date"] = pd.to_datetime(records["Origin date"])
    records["Target date"] = pd.to_datetime(records["Target date"])
    origins = pd.DatetimeIndex(records["Origin date"].unique()).sort_values()
    if len(origins) < 4:
        return {
            "available": False,
            "reason": (
                "Leakage-safe auto-selection needs at least four rolling origins "
                "so earlier origins can select a model and later origins can evaluate it."
            ),
            "selections": pd.DataFrame(),
            "summary": None,
            "warmup_count": 0,
        }

    warmup_count = max(2, len(origins) // 2)
    choices: list[dict[str, object]] = []
    selected_actuals: list[float] = []
    selected_forecasts: list[float] = []

    for current_origin in origins[warmup_count:]:
        prior = records.loc[
            (records["Origin date"] < current_origin)
            & (records["Target date"] <= current_origin)
        ]
        prior_origin_count = int(prior["Origin date"].nunique())
        if prior_origin_count < 2:
            continue

        candidates = []
        model_order = list(records["Model"].drop_duplicates())
        for model in model_order:
            model_history = prior.loc[prior["Model"] == model]
            if model_history["Origin date"].nunique() != prior_origin_count:
                continue
            scores = _score(
                model_history["Actual"].to_numpy(dtype=float),
                model_history["Forecast"].to_numpy(dtype=float),
            )
            value = float(scores[metric])
            if np.isfinite(value):
                candidates.append((value, model))
        if not candidates:
            continue

        selection_score, selected_model = min(candidates, key=lambda item: item[0])
        holdout = records.loc[
            (records["Origin date"] == current_origin)
            & (records["Model"] == selected_model)
        ]
        if holdout.empty:
            continue
        holdout_scores = _score(
            holdout["Actual"].to_numpy(dtype=float),
            holdout["Forecast"].to_numpy(dtype=float),
        )
        choices.append({
            "Origin": current_origin,
            "Selected model": selected_model,
            "Selection WAPE": selection_score if metric == "WAPE" else float("nan"),
            "Selection score": selection_score,
            "Prior origins used": prior_origin_count,
            "Holdout points": holdout_scores["Forecast points"],
            "Holdout WAPE": holdout_scores["WAPE"],
            "Holdout WAPE-based accuracy": holdout_scores["WAPE-based accuracy"],
            "Holdout MAE": holdout_scores["MAE"],
        })
        selected_actuals.extend(holdout["Actual"].to_numpy(dtype=float).tolist())
        selected_forecasts.extend(holdout["Forecast"].to_numpy(dtype=float).tolist())

    if not choices:
        return {
            "available": False,
            "reason": (
                "There were not enough completed prior-origin results to select a "
                "model and evaluate it on a later origin."
            ),
            "selections": pd.DataFrame(),
            "summary": None,
            "warmup_count": warmup_count,
        }

    selected_summary = _score(
        np.asarray(selected_actuals, dtype=float),
        np.asarray(selected_forecasts, dtype=float),
    )
    return {
        "available": True,
        "reason": "",
        "selections": pd.DataFrame(choices),
        "summary": selected_summary,
        "warmup_count": warmup_count,
        "metric": metric,
    }

