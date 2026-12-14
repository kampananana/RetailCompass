"""Compare IQR-capped training data and leakage-safe stochastic forecast intervals."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

LAB_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB_ROOT))

from lab.forecasting import (  # noqa: E402
    forecast_all,
    minimum_training_size,
    model_names_for_frequency,
    prepare_series,
)


DATA_FILE = LAB_ROOT / "data" / "retail-daily-sales.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
RUNS = (
    ("daily", 7),
    ("weekly", 4),
    ("monthly", 6),
    ("quarterly", 1),
)
IQR_MULTIPLIER = 1.5
INTERVAL_COVERAGE = 0.80
BOOTSTRAP_SAMPLES = 2000
RANDOM_SEED = 42


def _cap_training_outliers(train: pd.Series) -> pd.Series:
    """Winsorize only the training fold using its own 1.5-IQR fences."""
    first_quartile, third_quartile = train.quantile([0.25, 0.75])
    spread = float(third_quartile - first_quartile)
    lower = max(float(first_quartile) - IQR_MULTIPLIER * spread, 0.0)
    upper = float(third_quartile) + IQR_MULTIPLIER * spread
    return train.clip(lower=lower, upper=upper)


def _point_metrics(forecasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = ["Frequency", "Horizon", "Variant", "Model"]
    for (frequency, horizon, variant, model), group in forecasts.groupby(
        group_columns,
        sort=False,
    ):
        actual = group["Actual"].to_numpy(dtype=float)
        predicted = group["Forecast"].to_numpy(dtype=float)
        absolute_error = np.abs(actual - predicted)
        nonzero_actual = actual != 0
        volume = float(np.abs(actual).sum())
        rows.append({
            "Frequency": frequency,
            "Horizon": horizon,
            "Variant": variant,
            "Model": model,
            "Forecast points": len(group),
            "Origins": int(group["Origin date"].nunique()),
            "MAE": float(absolute_error.mean()),
            "RMSE": float(np.sqrt(np.mean(np.square(actual - predicted)))),
            "WAPE": float(absolute_error.sum() / volume) if volume else float("nan"),
            "MAPE": (
                float(np.mean(absolute_error[nonzero_actual] / np.abs(actual[nonzero_actual])))
                if nonzero_actual.any()
                else float("nan")
            ),
        })

    metrics = pd.DataFrame(rows)
    baseline_wape = metrics.loc[
        metrics["Variant"] == "baseline",
        ["Frequency", "Horizon", "Model", "WAPE"],
    ].rename(columns={"WAPE": "Baseline WAPE"})
    metrics = metrics.merge(
        baseline_wape,
        on=["Frequency", "Horizon", "Model"],
        how="left",
    )
    metrics["WAPE change vs baseline (%)"] = (
        (metrics["WAPE"] - metrics["Baseline WAPE"])
        / metrics["Baseline WAPE"].replace(0, np.nan)
        * 100
    )
    return metrics


def _stochastic_intervals(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Bootstrap only matured, prior-origin errors at the same forecast lead."""
    rng = np.random.default_rng(RANDOM_SEED)
    alpha = (1.0 - INTERVAL_COVERAGE) / 2.0
    interval_rows = []

    for (frequency, horizon, current_origin), current in forecasts.groupby(
        ["Frequency", "Horizon", "Origin date"],
        sort=True,
    ):
        for row in current.to_dict(orient="records"):
            prior = forecasts.loc[
                (forecasts["Frequency"] == frequency)
                & (forecasts["Horizon"] == horizon)
                & (forecasts["Variant"] == row["Variant"])
                & (forecasts["Model"] == row["Model"])
                & (forecasts["Lead"] == row["Lead"])
                & (forecasts["Origin date"] < current_origin)
                & (forecasts["Target date"] <= current_origin)
            ]
            if prior.empty:
                continue

            residuals = (prior["Actual"] - prior["Forecast"]).to_numpy(dtype=float)
            sampled_errors = rng.choice(
                residuals,
                size=BOOTSTRAP_SAMPLES,
                replace=True,
            )
            simulated = np.maximum(row["Forecast"] + sampled_errors, 0.0)
            lower, upper = np.quantile(simulated, [alpha, 1.0 - alpha])
            interval_rows.append({
                "Frequency": frequency,
                "Horizon": horizon,
                "Variant": row["Variant"],
                "Model": row["Model"],
                "Origin date": current_origin,
                "Target date": row["Target date"],
                "Lead": row["Lead"],
                "Actual": row["Actual"],
                "Lower 80%": float(lower),
                "Upper 80%": float(upper),
                "Prior residuals": len(residuals),
                "Covered": bool(lower <= row["Actual"] <= upper),
                "Width": float(upper - lower),
            })

    if not interval_rows:
        return pd.DataFrame(columns=[
            "Frequency",
            "Horizon",
            "Variant",
            "Model",
            "Origin date",
            "Target date",
            "Lead",
            "Actual",
            "Lower 80%",
            "Upper 80%",
            "Prior residuals",
            "Covered",
            "Width",
        ])
    return pd.DataFrame(interval_rows)


def _interval_metrics(intervals: pd.DataFrame) -> pd.DataFrame:
    if intervals.empty:
        return pd.DataFrame(columns=[
            "Frequency",
            "Horizon",
            "Variant",
            "Model",
            "Interval points",
            "Empirical coverage",
            "Mean interval width",
            "Mean prior residuals",
        ])

    return (
        intervals.groupby(
            ["Frequency", "Horizon", "Variant", "Model"],
            sort=False,
        )
        .agg(
            **{
                "Interval points": ("Covered", "size"),
                "Empirical coverage": ("Covered", "mean"),
                "Mean interval width": ("Width", "mean"),
                "Mean prior residuals": ("Prior residuals", "mean"),
            }
        )
        .reset_index()
    )


def _write_pdf_report(
    metrics: pd.DataFrame,
    availability: pd.DataFrame,
    failures: pd.DataFrame,
) -> Path:
    report_path = OUTPUT_DIR / "iqr_model_comparison_report.pdf"
    with PdfPages(report_path) as pdf:
        for frequency, horizon in RUNS:
            config = availability.loc[
                (availability["Frequency"] == frequency)
                & (availability["Horizon"] == horizon)
            ].iloc[0]
            period_unit = {
                "daily": "day",
                "weekly": "week",
                "monthly": "month",
                "quarterly": "quarter",
            }[frequency]
            period_label = period_unit if horizon == 1 else f"{period_unit}s"
            figure, axis = plt.subplots(figsize=(11.7, 8.3))
            axis.axis("off")
            axis.text(
                0.02,
                0.97,
                f"IQR vs Baseline Model Comparison: {frequency.title()} Forecast",
                fontsize=18,
                fontweight="bold",
                va="top",
                transform=axis.transAxes,
            )
            axis.text(
                0.02,
                0.91,
                (
                    f"Horizon: {horizon} {period_label} | Holdout: one latest cutoff | "
                    f"Training periods: {config['Training periods']} of {config['Periods']}"
                ),
                fontsize=11,
                va="top",
                transform=axis.transAxes,
            )
            axis.text(
                0.02,
                0.86,
                (
                    f"Origin: {config['Origin date']} | Test: {config['Test start']} "
                    f"to {config['Test end']} | {config['Status']}"
                ),
                fontsize=10,
                va="top",
                transform=axis.transAxes,
            )

            subset = metrics.loc[
                (metrics["Frequency"] == frequency)
                & (metrics["Horizon"] == horizon)
            ]
            if subset.empty:
                table_rows = [["No successful forecasts", "—", "—", "—"]]
            else:
                pivot = subset.pivot(index="Model", columns="Variant", values="WAPE")
                table_rows = []
                model_order = model_names_for_frequency(frequency)
                for model in model_order:
                    if model not in pivot.index:
                        continue
                    baseline = pivot.loc[model].get("baseline", np.nan)
                    iqr = pivot.loc[model].get("iqr_capped_training", np.nan)
                    difference = (iqr - baseline) * 100
                    table_rows.append([
                        model,
                        f"{baseline:.2%}" if pd.notna(baseline) else "n/a",
                        f"{iqr:.2%}" if pd.notna(iqr) else "n/a",
                        f"{difference:+.2f} pp" if pd.notna(difference) else "n/a",
                    ])

            table = axis.table(
                cellText=table_rows,
                colLabels=["Model", "Baseline WAPE", "IQR WAPE", "Change (pp)"],
                cellLoc="center",
                colLoc="center",
                bbox=[0.02, 0.39, 0.72, 0.40],
                colWidths=[0.32, 0.22, 0.22, 0.24],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 1.5)

            frequency_failures = failures.loc[
                failures.get("frequency", pd.Series(dtype=str)) == frequency
            ]
            failure_message = (
                "Model failures: none."
                if frequency_failures.empty
                else f"Model failures: {len(frequency_failures)}; see the failure CSV."
            )
            axis.text(
                0.02,
                0.33,
                (
                    "Method: IQR fences (1.5 x IQR) are calculated from each training "
                    "series only and cap its outliers. The holdout actuals are never "
                    "capped. Both variants use the same latest holdout dates."
                ),
                fontsize=10,
                va="top",
                wrap=True,
                transform=axis.transAxes,
            )
            axis.text(
                0.02,
                0.24,
                (
                    "Only one holdout origin is used, so results are a single-period "
                    "comparison and are not a stable estimate of future performance. "
                    "Stochastic intervals are not estimated: there are no earlier "
                    "holdout residuals available at this origin."
                ),
                fontsize=10,
                va="top",
                wrap=True,
                transform=axis.transAxes,
            )
            axis.text(
                0.02,
                0.12,
                failure_message,
                fontsize=10,
                va="top",
                transform=axis.transAxes,
            )
            pdf.savefig(figure, bbox_inches="tight")
            plt.close(figure)
    return report_path


def run() -> None:
    raw = pd.read_csv(DATA_FILE)
    forecast_rows: list[dict[str, object]] = []
    failure_rows: list[dict[str, str]] = []
    availability_rows: list[dict[str, object]] = []

    for frequency, horizon in RUNS:
        series = prepare_series(raw, frequency)
        minimum_train = minimum_training_size(frequency)
        required_train = (
            minimum_train - 1
            if frequency == "quarterly" and horizon == 1
            else minimum_train
        )
        origin = len(series) - horizon
        if origin < required_train:
            availability_rows.append({
                "Frequency": frequency,
                "Horizon": horizon,
                "Periods": len(series),
                "Minimum training periods": minimum_train,
                "Training periods": max(origin, 0),
                "Origin date": "",
                "Test start": "",
                "Test end": "",
                "Origins run": 0,
                "Status": (
                    "Skipped: insufficient history; requires at least "
                    f"{minimum_train + horizon} periods."
                ),
            })
            continue

        origins = [origin]
        models = model_names_for_frequency(frequency)
        quarterly_minimum_note = (
            "Quarterly run uses 7 training quarters, one below the lab minimum of 8; "
            "SARIMA emitted short-seasonal-history estimation warnings."
            if frequency == "quarterly"
            else ""
        )
        availability_rows.append({
            "Frequency": frequency,
            "Horizon": horizon,
            "Periods": len(series),
            "Minimum training periods": minimum_train,
            "Training periods": origin,
            "Origin date": series.index[origin - 1].date().isoformat(),
            "Test start": series.index[origin].date().isoformat(),
            "Test end": series.index[-1].date().isoformat(),
            "Origins run": len(origins),
            "Status": quarterly_minimum_note or "Completed at latest cutoff.",
        })

        for variant in ("baseline", "iqr_capped_training"):
            for origin in origins:
                original_train = series.iloc[:origin]
                train = (
                    original_train
                    if variant == "baseline"
                    else _cap_training_outliers(original_train)
                )
                actual = series.iloc[origin:origin + horizon]
                predictions, failures = forecast_all(
                    train,
                    steps=horizon,
                    frequency=frequency,
                    model_names=models,
                )
                origin_date = str(original_train.index[-1].date())
                failure_rows.extend({
                    **failure,
                    "frequency": frequency,
                    "horizon": str(horizon),
                    "variant": variant,
                    "origin": origin_date,
                } for failure in failures)

                for model in predictions.columns:
                    for lead, (target_date, actual_value, predicted_value) in enumerate(
                        zip(
                            actual.index,
                            actual.to_numpy(dtype=float),
                            predictions[model].to_numpy(dtype=float),
                        ),
                        start=1,
                    ):
                        forecast_rows.append({
                            "Frequency": frequency,
                            "Horizon": horizon,
                            "Variant": variant,
                            "Model": model,
                            "Origin date": pd.Timestamp(origin_date),
                            "Target date": target_date,
                            "Lead": lead,
                            "Actual": float(actual_value),
                            "Forecast": float(predicted_value),
                        })

    forecasts = pd.DataFrame(forecast_rows)
    failures = pd.DataFrame(failure_rows, columns=[
        "model",
        "error",
        "frequency",
        "horizon",
        "variant",
        "origin",
    ])
    availability = pd.DataFrame(availability_rows)
    point_metrics = _point_metrics(forecasts)
    intervals = _stochastic_intervals(forecasts)
    interval_metrics = _interval_metrics(intervals)
    report_path = _write_pdf_report(point_metrics, availability, failures)

    forecasts.to_csv(OUTPUT_DIR / "single_origin_forecasts.csv", index=False)
    point_metrics.to_csv(OUTPUT_DIR / "single_origin_point_metrics.csv", index=False)
    intervals.to_csv(OUTPUT_DIR / "single_origin_stochastic_intervals.csv", index=False)
    interval_metrics.to_csv(
        OUTPUT_DIR / "single_origin_stochastic_interval_metrics.csv",
        index=False,
    )
    failures.to_csv(OUTPUT_DIR / "single_origin_model_failures.csv", index=False)
    availability.to_csv(OUTPUT_DIR / "single_origin_availability.csv", index=False)

    print(availability.to_string(index=False))
    print(f"\nForecast points: {len(forecasts)}; model failures: {len(failures)}")
    print(f"Stochastic intervals: {len(intervals)} ({INTERVAL_COVERAGE:.0%} nominal coverage)")
    print(f"PDF report: {report_path}")
    print(f"Results saved only in: {OUTPUT_DIR}")
    print("\nPoint forecast metrics:")
    print(point_metrics.to_string(index=False))
    print("\nStochastic interval metrics:")
    print(interval_metrics.to_string(index=False))


if __name__ == "__main__":
    run()
