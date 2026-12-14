"""Before/after inventory states, CSV validation, source reset, tooltips and charts."""
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as app_module
import workspace

DEMO_CSV = (ROOT / "demo" / "inventory_demo_upload.csv").read_bytes()


class InventoryStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.patches = [
            patch.object(workspace, "INVENTORY_CSV", base / "inventory_snapshot.csv"),
            patch.object(workspace, "INVENTORY_META", base / "inventory_source.json"),
            patch.object(workspace, "INVENTORY_BACKUPS", base / "backups"),
        ]
        for p in self.patches:
            p.start()
        workspace._clear_caches()
        app_module.app.config["AUTH_DISABLED"] = True
        self.client = app_module.app.test_client()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        workspace._clear_caches()
        self.tmp.cleanup()

    def preview(self, data: bytes, name="inv.csv"):
        return self.client.post(
            "/inventory/import/preview",
            data={"inventory_file": (io.BytesIO(data), name)},
            content_type="multipart/form-data",
        )

    def import_demo(self):
        html = self.preview(DEMO_CSV, "inventory_demo_upload.csv").get_data(as_text=True)
        token = html.split('name="preview_token" value="')[1].split('"')[0]
        return self.client.post("/inventory/import/apply", data={"preview_token": token})

    # --- before state -------------------------------------------------------
    def test_browsing_never_creates_or_synthesizes_inventory(self):
        for path in ("/", "/inventory", "/products", "/demand-forecast", "/export/inventory.csv"):
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertFalse(workspace.INVENTORY_CSV.exists())
        self.assertTrue(workspace._read_inventory().empty)

    def test_overview_and_inventory_show_unavailable_state(self):
        overview = self.client.get("/").get_data(as_text=True)
        self.assertIn("Inventory information unavailable", overview)
        self.assertIn("Inventory data unavailable", overview)
        self.assertNotIn("Recorded stock health", overview)
        inventory = self.client.get("/inventory").get_data(as_text=True)
        self.assertIn("No inventory data recorded yet", inventory)

    # --- validation + preview ----------------------------------------------
    def test_preview_rejects_bad_files_without_saving(self):
        self.assertEqual(self.preview(b"a,b\n1,2\n").status_code, 400)
        self.assertEqual(self.preview(b"").status_code, 400)
        bad = b"product_name,category,on_hand,reorder_level\nFace Cream,Beauty,abc,5\n,Beauty,-2,x\nFace Cream,Beauty,3,5\n"
        html = self.preview(bad).get_data(as_text=True)
        self.assertIn("Row 2", html)
        self.assertIn("Row 3", html)
        self.assertIn("duplicate", html)
        self.assertFalse(workspace.INVENTORY_CSV.exists())

    def test_sku_column_is_optional_but_must_match_when_given(self):
        ok = b"product_name,category,on_hand,reorder_level\nFace Cream,Beauty,10,5\n"
        self.assertEqual(self.preview(ok).status_code, 200)
        wrong = b"sku,product_name,category,on_hand,reorder_level\nX-1,Face Cream,Beauty,10,5\n"
        self.assertEqual(self.preview(wrong).status_code, 400)

    def test_preview_does_not_write_and_reports_resulting_states(self):
        response = self.preview(DEMO_CSV, "inventory_demo_upload.csv")
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("After import:", html)
        self.assertIn("inventory_demo_upload.csv", html)
        self.assertFalse(workspace.INVENTORY_CSV.exists())

    # --- after state + reset ------------------------------------------------
    def test_import_populates_stock_health_and_reset_restores_unavailable(self):
        self.assertEqual(self.import_demo().status_code, 302)
        self.assertTrue(workspace.INVENTORY_CSV.exists())
        overview = self.client.get("/").get_data(as_text=True)
        self.assertIn("Recorded stock health", overview)
        self.assertIn("Inventory connected", overview)
        self.assertNotIn("Inventory information unavailable", overview)
        plan, _ = workspace._stock_plan()
        counts = workspace._status_counts(plan)
        for key in ("n_healthy", "n_low", "n_out", "n_over"):
            self.assertGreater(counts[key], 0, key)
        info = workspace.inventory_source_info()
        self.assertTrue(info["connected"])
        self.assertEqual(info["filename"], "inventory_demo_upload.csv")

        self.assertEqual(self.client.post("/inventory/reset").status_code, 302)
        self.assertFalse(workspace.INVENTORY_CSV.exists())
        self.assertEqual(len(list(workspace.INVENTORY_BACKUPS.glob("inventory_snapshot_*.csv"))), 1)
        self.assertIn("Inventory information unavailable", self.client.get("/").get_data(as_text=True))
        self.assertEqual(self.client.post("/inventory/reset").status_code, 400)


class ChartAndTooltipTests(unittest.TestCase):
    def setUp(self):
        app_module.app.config["AUTH_DISABLED"] = True
        self.client = app_module.app.test_client()

    def test_y_axis_title_never_overlaps_tick_labels(self):
        import pandas as pd
        for scale in (50, 5_000, 5_000_000, 500_000_000):
            series = pd.Series([scale, scale * 2, scale * 3], index=pd.date_range("2024-01-01", periods=3))
            chart = workspace._line_chart(series)
            widest = max(len(t["label"]) for t in chart["y_ticks"]) * workspace.CHAR_WIDTH
            label_start = chart["left"] - workspace.TICK_GAP - widest
            title_right_edge = chart["y_title_x"] + 8
            self.assertGreater(label_start, title_right_edge, f"overlap at scale {scale}")

    def test_prediction_has_line_chart_backtest_and_working_tooltips(self):
        html = self.client.get("/demand-forecast?frequency=monthly&horizon=6").get_data(as_text=True)
        self.assertEqual(html.count('class="line-chart"'), 2)
        self.assertIn("Actual vs predicted", html)
        self.assertIn("Units sold", html)
        self.assertNotIn("ⓘ", html)
        self.assertNotIn("forecast-bar", html)
        self.assertGreaterEqual(html.count('class="info-tip'), 5)
        self.assertIn('data-tip="How historical sales are grouped', html)
        self.assertIn('tabindex="0"', html)

    def test_forecast_backtest_compares_actual_with_predicted(self):
        data = workspace.forecast_page({"frequency": "monthly", "horizon": "6"})
        backtest = data["backtest"]
        self.assertTrue(backtest["available"])
        self.assertEqual(len(backtest["rows"]), backtest["holdout"])
        self.assertIsNotNone(backtest["wape"])
        yearly = workspace.forecast_page({"frequency": "yearly", "horizon": "2"})
        self.assertTrue(yearly.get("not_enough_data"))


if __name__ == "__main__":
    unittest.main()
