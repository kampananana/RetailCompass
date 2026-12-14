import io
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab.forecasting import (
    auto_select_prior_only,
    forecast_all,
    next_index,
    prepare_series,
    run_backtest,
)


class HorizonForecastingTests(unittest.TestCase):
    def setUp(self):
        import app as app_module
        app_module.app.config["AUTH_DISABLED"] = True      # forecasting tests skip login

    def test_login_required_logout_and_csrf(self):
        import app as app_module
        app_module.app.config["AUTH_DISABLED"] = False
        import auth
        auth.AUTH_JSON = ROOT / "data" / "_test_auth.json"
        from werkzeug.security import generate_password_hash
        auth.AUTH_JSON.write_text(
            '{"username": "tester", "password_hash": "%s"}' % generate_password_hash("pw12345")
        )
        try:
            client = app_module.app.test_client()
            self.assertEqual(client.get("/health").status_code, 200)
            r = client.get("/products")
            self.assertEqual(r.status_code, 302)
            self.assertIn("/login", r.headers["Location"])
            self.assertEqual(client.post("/login", data={"username": "tester", "password": "pw12345"}).status_code, 400)  # no CSRF
            page = client.get("/login").get_data(as_text=True)
            token = page.split('name="csrf_token" value="')[1].split('"')[0]
            bad = client.post("/login", data={"csrf_token": token, "username": "tester", "password": "nope"})
            self.assertEqual(bad.status_code, 401)
            token = bad.get_data(as_text=True).split('name="csrf_token" value="')[1].split('"')[0]
            ok = client.post("/login?next=//evil.com", data={"csrf_token": token, "username": "tester", "password": "pw12345"})
            self.assertEqual(ok.status_code, 302)
            self.assertNotIn("evil.com", ok.headers["Location"])
            self.assertEqual(client.get("/products").status_code, 200)
            page = client.get("/products").get_data(as_text=True)
            token = page.split('name="csrf_token" value="')[1].split('"')[0]
            self.assertEqual(client.post("/logout", data={"csrf_token": token}).status_code, 302)
            self.assertEqual(client.get("/products").status_code, 302)
        finally:
            auth.AUTH_JSON.unlink(missing_ok=True)
            app_module.app.config["AUTH_DISABLED"] = True

    def test_daily_gaps_are_filled_with_zero(self):
        raw = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-03"],
            "units_sold": [3, 5],
        })

        series = prepare_series(raw, "daily")

        self.assertEqual(len(series), 3)
        np.testing.assert_array_equal(series.to_numpy(), [3.0, 0.0, 5.0])

    def test_monthly_gaps_are_filled_with_zero(self):
        raw = pd.DataFrame({
            "date": ["2024-01-05", "2024-03-05"],
            "units_sold": [3, 5],
        })

        series = prepare_series(raw, "monthly")

        self.assertEqual(list(series.index), list(pd.date_range("2024-01-01", periods=3, freq="MS")))
        np.testing.assert_array_equal(series.to_numpy(), [3.0, 0.0, 5.0])

    def test_weekly_aggregation_uses_complete_monday_to_sunday_weeks(self):
        raw = pd.DataFrame({
            "date": ["2024-01-03", "2024-01-07", "2024-01-08", "2024-01-14", "2024-01-21"],
            "units_sold": [10, 5, 2, 3, 50],
        })

        series = prepare_series(raw, "weekly")

        self.assertEqual(list(series.index), list(pd.date_range("2024-01-08", periods=2, freq="W-MON")))
        self.assertEqual(series.iloc[0], 5.0)
        self.assertEqual(series.iloc[1], 50.0)

    def test_weekly_aggregation_rejects_data_with_no_complete_week(self):
        raw = pd.DataFrame({
            "date": ["2024-01-03", "2024-01-05"],
            "units_sold": [10, 5],
        })

        with self.assertRaisesRegex(ValueError, "complete Monday-to-Sunday week"):
            prepare_series(raw, "weekly")

    def test_distinct_source_rows_on_one_date_are_both_counted(self):
        raw = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01"],
            "units_sold": [3, 3],
            "store_id": ["S1", "S2"],
        })

        series = prepare_series(raw, "daily")

        self.assertEqual(series.iloc[0], 6.0)

    def test_monthly_forecast_index_starts_at_next_month(self):
        train = pd.Series(
            [1.0, 2.0],
            index=pd.date_range("2024-01-01", periods=2, freq="MS"),
        )

        result = next_index(train, 3, "monthly")

        self.assertEqual(list(result), list(pd.date_range("2024-03-01", periods=3, freq="MS")))

    def test_quarterly_and_yearly_series_are_aggregated_and_filled(self):
        raw = pd.DataFrame({
            "date": ["2023-01-05", "2023-05-05", "2024-02-05"],
            "units_sold": [3, 5, 7],
        })

        quarterly = prepare_series(raw, "quarterly")
        yearly = prepare_series(raw, "yearly")

        np.testing.assert_array_equal(quarterly.to_numpy(), [3.0, 5.0, 0.0, 0.0, 7.0])
        np.testing.assert_array_equal(yearly.to_numpy(), [8.0, 7.0])

    def test_quarterly_and_yearly_forecast_indexes(self):
        quarterly = pd.Series(
            [1.0, 2.0],
            index=pd.date_range("2024-01-01", periods=2, freq="QS"),
        )
        yearly = pd.Series(
            [1.0, 2.0],
            index=pd.date_range("2023-01-01", periods=2, freq="YS"),
        )

        quarterly_result = next_index(quarterly, 3, "quarterly")
        yearly_result = next_index(yearly, 3, "yearly")

        self.assertEqual(list(quarterly_result), list(pd.date_range("2024-07-01", periods=3, freq="QS")))
        self.assertEqual(list(yearly_result), list(pd.date_range("2025-01-01", periods=3, freq="YS")))

    def test_forecasters_return_requested_horizon(self):
        train = pd.Series(
            np.arange(1.0, 15.0),
            index=pd.date_range("2024-01-01", periods=14, freq="D"),
        )

        predictions, failures = forecast_all(
            train,
            steps=3,
            frequency="daily",
            model_names=("Naive", "Seasonal Naive"),
        )

        self.assertEqual(predictions.shape, (3, 2))
        self.assertEqual(len(failures), 0)
        self.assertTrue(np.isfinite(predictions.to_numpy()).all())

    def test_weekly_prophet_is_deterministic(self):
        periods = np.arange(60, dtype=float)
        train = pd.Series(
            400.0 + 2.0 * periods + 20.0 * np.sin(2.0 * np.pi * periods / 52.0),
            index=pd.date_range("2023-01-02", periods=60, freq="W-MON"),
        )

        first, first_failures = forecast_all(
            train,
            steps=4,
            frequency="weekly",
            model_names=("Prophet",),
        )
        second, second_failures = forecast_all(
            train,
            steps=4,
            frequency="weekly",
            model_names=("Prophet",),
        )

        self.assertEqual(first_failures, [])
        self.assertEqual(second_failures, [])
        np.testing.assert_allclose(first.to_numpy(), second.to_numpy(), rtol=0.0, atol=1e-8)

    def test_prophet_retries_with_lbfgs_after_runtime_error(self):
        train = pd.Series(
            np.arange(1.0, 31.0),
            index=pd.date_range("2024-01-01", periods=30, freq="D"),
        )

        with patch("lab.forecasting.Prophet") as prophet_class:
            first_model = prophet_class.return_value
            first_model.fit.side_effect = RuntimeError("intermittent optimizer failure")
            retry_model = Mock()
            prophet_class.side_effect = [first_model, retry_model]
            retry_model.predict.return_value = pd.DataFrame({"yhat": [10.0, 11.0, 12.0]})

            predictions, failures = forecast_all(
                train,
                steps=3,
                frequency="daily",
                model_names=("Prophet",),
            )

        self.assertEqual(failures, [])
        np.testing.assert_array_equal(predictions["Prophet"].to_numpy(), [10.0, 11.0, 12.0])
        self.assertEqual(first_model.fit.call_args.kwargs["algorithm"], "LBFGS")
        self.assertEqual(retry_model.fit.call_args.kwargs["algorithm"], "LBFGS")

    def test_croston_sba_handles_intermittent_daily_values(self):
        train = pd.Series(
            [0.0, 0.0, 4.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 5.0],
            index=pd.date_range("2024-01-01", periods=10, freq="D"),
        )

        predictions, failures = forecast_all(
            train,
            steps=3,
            frequency="daily",
            model_names=("Croston SBA",),
        )

        self.assertEqual(len(failures), 0)
        self.assertEqual(predictions.shape, (3, 1))
        self.assertTrue((predictions["Croston SBA"] > 0).all())

    def test_weekly_profile_disaggregates_weekly_total_to_days(self):
        train = pd.Series(
            np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 8),
            index=pd.date_range("2024-01-01", periods=56, freq="D"),
        )

        predictions, failures = forecast_all(
            train,
            steps=7,
            frequency="daily",
            model_names=("Weekly Profile",),
        )

        self.assertEqual(len(failures), 0)
        self.assertEqual(predictions.shape, (7, 1))
        self.assertAlmostEqual(predictions["Weekly Profile"].sum(), 28.0)

    def test_weekly_horizon_generates_four_weeks(self):
        train = pd.Series(
            np.arange(1.0, 61.0),
            index=pd.date_range("2023-01-02", periods=60, freq="W-MON"),
        )

        predictions, failures = forecast_all(
            train,
            steps=4,
            frequency="weekly",
            model_names=("Naive", "Seasonal Naive"),
        )

        self.assertEqual(predictions.shape, (4, 2))
        self.assertEqual(len(failures), 0)
        self.assertEqual(predictions.index[-1], train.index[-1] + pd.Timedelta(weeks=4))

    def test_rolling_backtest_forecasts_without_using_same_origin_actuals(self):
        series = pd.Series(
            np.arange(1.0, 101.0),
            index=pd.date_range("2024-01-01", periods=100, freq="D"),
        )

        result = run_backtest(
            series,
            horizon=3,
            frequency="daily",
            max_origins=3,
            model_names=("Naive",),
        )

        self.assertEqual(result["summary"].iloc[0]["Forecast points"], 9)
        latest = result["forecasts"].sort_values("Origin date").tail(3)
        self.assertTrue((latest["Forecast"] == latest["Forecast"].iloc[0]).all())
        self.assertEqual(result["by_lead"]["Lead"].nunique(), 3)

    def test_auto_selection_uses_only_actuals_matured_by_each_origin(self):
        origins = pd.date_range("2024-01-01", periods=4, freq="MS")
        actuals = {
            pd.Timestamp("2024-02-01"): 100.0,
            pd.Timestamp("2024-03-01"): 100.0,
            pd.Timestamp("2024-04-01"): 110.0,
            pd.Timestamp("2024-05-01"): 110.0,
            pd.Timestamp("2024-06-01"): 110.0,
            pd.Timestamp("2024-07-01"): 100.0,
            pd.Timestamp("2024-08-01"): 100.0,
        }
        rows = []
        for origin in origins:
            for lead in range(1, 5):
                target = origin + pd.offsets.MonthBegin(lead)
                actual = actuals[target]
                for model, prediction in (("A", 100.0), ("B", 110.0)):
                    rows.append({
                        "Model": model,
                        "Origin date": origin,
                        "Target date": target,
                        "Lead": lead,
                        "Actual": actual,
                        "Forecast": prediction,
                    })

        selection = auto_select_prior_only(pd.DataFrame(rows))

        self.assertTrue(selection["available"])
        first_choice = selection["selections"].iloc[0]
        self.assertEqual(first_choice["Selected model"], "A")
        self.assertEqual(first_choice["Prior origins used"], 2)

    def test_auto_selection_requires_multiple_origins(self):
        rows = pd.DataFrame({
            "Model": ["A", "A", "A"],
            "Origin date": pd.to_datetime(["2024-01-01"] * 3),
            "Target date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "Actual": [1.0, 1.0, 1.0],
            "Forecast": [1.0, 1.0, 1.0],
        })

        selection = auto_select_prior_only(rows)

        self.assertFalse(selection["available"])

    def test_chart_selects_shared_origin_with_lowest_mean_model_wape(self):
        import app as app_module

        rows = []
        for origin, actuals in (
            ("2024-01-01", [10.0, 20.0]),
            ("2024-02-01", [20.0, 30.0]),
        ):
            for lead, actual in enumerate(actuals, start=1):
                rows.extend([
                    {
                        "Model": "A",
                        "Origin date": pd.Timestamp(origin),
                        "Target date": pd.Timestamp(origin) + pd.Timedelta(days=lead),
                        "Lead": lead,
                        "Actual": actual,
                        "Forecast": actual if origin == "2024-01-01" else actual + 10,
                    },
                    {
                        "Model": "B",
                        "Origin date": pd.Timestamp(origin),
                        "Target date": pd.Timestamp(origin) + pd.Timedelta(days=lead),
                        "Lead": lead,
                        "Actual": actual,
                        "Forecast": actual if origin == "2024-02-01" else actual + 10,
                    },
                ])
        forecasts = pd.DataFrame(rows)

        best = app_module._best_origin_forecasts(forecasts)
        actual_by_lead = app_module._average_actual_by_lead(forecasts)

        self.assertEqual(best["Origin date"].nunique(), 1)
        self.assertEqual(best["Origin date"].iloc[0], pd.Timestamp("2024-02-01"))
        self.assertEqual(best["Model"].nunique(), 2)
        self.assertEqual(actual_by_lead["Actual"].tolist(), [15.0, 25.0])

    def test_flask_run_page_renders_auto_selection_results(self):
        import app as app_module

        origins = pd.date_range("2024-01-01", periods=4, freq="MS")
        forecasts = pd.DataFrame([
            {
                "Model": model,
                "Origin date": origin,
                "Target date": origin + pd.offsets.MonthBegin(lead),
                "Lead": lead,
                "Actual": 100.0,
                "Forecast": prediction,
            }
            for origin in origins
            for lead in range(1, 3)
            for model, prediction in (("A", 100.0), ("B", 110.0))
        ])
        series = pd.Series(
            [100.0] * 5,
            index=pd.date_range("2024-01-01", periods=5, freq="MS"),
        )
        backtest = {
            "summary": pd.DataFrame([{
                "Model": "A",
                "Forecast points": 8,
                "Successful origins": 4,
                "MAE": 1.0,
                "RMSE": 1.0,
                "WAPE": 0.1,
                "WAPE-based accuracy": 0.9,
                "MAPE": 0.1,
                "MAPE-based accuracy": 0.9,
            }]),
            "by_lead": pd.DataFrame([{
                "Model": "A",
                "Lead": 1,
                "Forecast points": 4,
                "MAE": 1.0,
                "WAPE": 0.1,
                "WAPE-based accuracy": 0.9,
                "MAPE": 0.1,
            }]),
            "forecasts": forecasts,
            "latest_forecast": pd.DataFrame([{
                "Date": pd.Timestamp("2024-05-01"),
                "Actual": 100.0,
                "A": 100.0,
            }]),
            "failures": [],
            "origins": [str(date.date()) for date in origins],
        }
        raw = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=5, freq="MS"),
            "units_sold": [100.0] * 5,
        })

        with (
            patch.object(app_module, "_read_input", return_value=(raw, "sample.csv")),
            patch.object(app_module, "prepare_series", return_value=series),
            patch.object(app_module, "run_backtest", return_value=backtest),
            patch.object(app_module, "_chart_data", return_value=""),
        ):
            response = app_module.app.test_client().post(
                "/run",
                data={
                    "frequency": "monthly",
                    "mode": "single",
                    "horizon": "2",
                    "max_origins": "4",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Automatic model selection by WAPE", response.data)
        self.assertIn(b"Leakage-safe selector holdout", response.data)
        self.assertIn(b"Chosen model", response.data)
        self.assertIn(b">A<", response.data)

    def test_flask_app_serves_interactive_form_and_health(self):
        import app

        client = app.app.test_client()
        self.assertEqual(client.get("/health").json, {"status": "ok"})
        response = client.get("/lab")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Run available models", response.data)
        self.assertIn(b"Weekly (1-12 weeks)", response.data)

    def test_sweep_runs_maximum_horizon_and_reports_every_lead(self):
        import app as app_module

        raw = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=120, freq="D"),
            "units_sold": np.arange(1.0, 121.0),
        })
        original_cache = app_module.RESULT_CACHE.copy()
        try:
            with (
                patch.object(app_module, "_read_input", return_value=(raw, "sample.csv")),
                patch.object(
                    app_module,
                    "run_backtest",
                    side_effect=lambda series, horizon, frequency, max_origins: run_backtest(
                        series,
                        horizon,
                        frequency,
                        max_origins,
                        model_names=("Naive",),
                    ),
                ) as backtest,
                patch.object(app_module, "_chart_data", return_value=""),
            ):
                response = app_module.app.test_client().post(
                    "/run",
                    data={
                        "frequency": "daily",
                        "mode": "sweep",
                        "horizon": "1",
                        "max_origins": "2",
                    },
                )

            self.assertEqual(response.status_code, 200)
            self.assertEqual(backtest.call_args.kwargs["horizon"], 60)
            self.assertIn(b"all leads from 1 to 60 days", response.data)
            self.assertIn(b"same rolling origins for every lead", response.data)
            self.assertIn(b">60<", response.data)
        finally:
            app_module.RESULT_CACHE.clear()
            app_module.RESULT_CACHE.update(original_cache)

    def test_sweep_uses_frequency_specific_maximum_horizons(self):
        import app as app_module

        dates = pd.date_range("2020-01-01", "2025-12-31", freq="D")
        raw = pd.DataFrame({
            "date": dates,
            "units_sold": np.ones(len(dates)),
        })
        horizon_limits = {
            "daily": 60,
            "weekly": 12,
            "monthly": 24,
            "quarterly": 8,
            "yearly": 10,
        }
        summary = pd.DataFrame([{
            "Model": "Naive",
            "Forecast points": 1,
            "Successful origins": 1,
            "MAE": 1.0,
            "RMSE": 1.0,
            "WAPE": 1.0,
            "WAPE-based accuracy": 0.0,
            "MAPE": 1.0,
            "MAPE-based accuracy": 0.0,
        }])
        lead_results = pd.DataFrame([{
            "Model": "Naive",
            "Lead": 1,
            "Forecast points": 1,
            "MAE": 1.0,
            "WAPE": 1.0,
            "WAPE-based accuracy": 0.0,
            "MAPE": 1.0,
        }])
        empty_forecasts = pd.DataFrame(columns=[
            "Model", "Origin date", "Target date", "Lead", "Actual", "Forecast",
        ])
        original_cache = app_module.RESULT_CACHE.copy()
        try:
            for frequency, maximum in horizon_limits.items():
                with self.subTest(frequency=frequency):
                    series = prepare_series(raw, frequency)
                    result = {
                        "summary": summary,
                        "by_lead": lead_results,
                        "forecasts": empty_forecasts,
                        "latest_forecast": pd.DataFrame([{
                            "Date": series.index[-1],
                            "Actual": float(series.iloc[-1]),
                        }]),
                        "failures": [],
                        "origins": [str(series.index[-1].date())],
                    }
                    with (
                        patch.object(
                            app_module,
                            "_read_input",
                            return_value=(raw, "sample.csv"),
                        ),
                        patch.object(
                            app_module,
                            "run_backtest",
                            return_value=result,
                        ) as backtest,
                        patch.object(app_module, "_chart_data", return_value=""),
                    ):
                        response = app_module.app.test_client().post(
                            "/run",
                            data={
                                "frequency": frequency,
                                "mode": "sweep",
                                "horizon": "1",
                                "max_origins": "2",
                            },
                        )

                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(backtest.call_args.kwargs["horizon"], maximum)
        finally:
            app_module.RESULT_CACHE.clear()
            app_module.RESULT_CACHE.update(original_cache)

    def test_invalid_csv_uploads_return_a_client_error(self):
        import app as app_module

        for content in (b"not,the,required,columns\n1,2,3,4\n", b"\xff"):
            with self.subTest(content=content):
                response = app_module.app.test_client().post(
                    "/run",
                    data={
                        "frequency": "daily",
                        "mode": "single",
                        "horizon": "1",
                        "max_origins": "2",
                        "data_file": (io.BytesIO(content), "invalid.csv"),
                    },
                    content_type="multipart/form-data",
                )

                self.assertEqual(response.status_code, 400)
                self.assertIn(b"Could not run the test", response.data)

    def test_download_cache_is_bounded_and_serves_csv(self):
        import app as app_module

        original_cache = app_module.RESULT_CACHE.copy()
        try:
            app_module.RESULT_CACHE.clear()
            app_module._cache_result("first", {"metrics": "Model,MAE\nNaive,1\n"})
            response = app_module.app.test_client().get("/download/first/metrics")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "text/csv")
            self.assertIn(b"Model,MAE", response.data)

            for position in range(app_module.MAX_CACHED_RESULTS):
                app_module._cache_result(
                    f"run-{position}",
                    {"metrics": f"Model,MAE\nNaive,{position}\n"},
                )

            self.assertEqual(len(app_module.RESULT_CACHE), app_module.MAX_CACHED_RESULTS)
            self.assertNotIn("first", app_module.RESULT_CACHE)
            self.assertIn(f"run-{app_module.MAX_CACHED_RESULTS - 1}", app_module.RESULT_CACHE)
        finally:
            app_module.RESULT_CACHE.clear()
            app_module.RESULT_CACHE.update(original_cache)


if __name__ == "__main__":
    unittest.main()
