import tempfile
import unittest
import gc
import os
from pathlib import Path

import pandas as pd

from agroguard.database import AgroDatabase
from agroguard.data_io import validate_dataframe
from agroguard.preprocessing import clean_dataframe
from agroguard.recommendations import generate_recommendations
from agroguard.models import run_kmeans, train_regression_models


class AgroguardServiceTests(unittest.TestCase):
    def test_database_save_and_reload(self):
        handle, db_path = tempfile.mkstemp(suffix=".db")
        os.close(handle)
        try:
            db = AgroDatabase(Path(db_path))
            df = pd.DataFrame({"ph": [6.5, 7.0], "yield": [20, 24]})
            upload_id = db.save_upload("test.csv", "Soil", "Observed / uploaded", df)
            reloaded = db.load_upload(upload_id)
            self.assertEqual(len(reloaded), 2)
            self.assertIn("ph", reloaded.columns)
        finally:
            del db
            gc.collect()
            if os.path.exists(db_path):
                os.unlink(db_path)

    def test_upload_preview_is_bounded_and_preserves_record_order(self):
        handle, db_path = tempfile.mkstemp(suffix=".db")
        os.close(handle)
        try:
            db = AgroDatabase(Path(db_path))
            frame = pd.DataFrame({"value": list(range(8))})
            upload_id = db.save_upload("preview.csv", "Soil", "Observed / uploaded", frame)
            preview = db.load_upload_preview(upload_id, limit=3)
            self.assertEqual(preview["value"].tolist(), [0, 1, 2])
            with self.assertRaises(ValueError):
                db.load_upload_preview(upload_id, limit=5001)
        finally:
            del db
            gc.collect()
            if os.path.exists(db_path):
                os.unlink(db_path)

    def test_local_settings_and_saved_reports_persist(self):
        handle, db_path = tempfile.mkstemp(suffix=".db")
        os.close(handle)
        db = None
        try:
            db = AgroDatabase(Path(db_path))
            self.assertEqual(db.get_setting("default_dataset_domain", "Soil"), "Soil")
            db.save_setting("dataset_preview_rows", 50)
            report_id = db.save_report("Test report", "<html>saved</html>")

            reopened = AgroDatabase(Path(db_path))
            self.assertEqual(reopened.get_setting("dataset_preview_rows"), 50)
            self.assertEqual(
                reopened.load_saved_report(report_id),
                "<html>saved</html>",
            )
            self.assertEqual(reopened.list_saved_reports()["name"].tolist(), ["Test report"])
            with self.assertRaises(ValueError):
                reopened.save_report("", "<html></html>")
            with self.assertRaises(ValueError):
                reopened.list_saved_reports(limit=0)
        finally:
            if db is not None:
                del db
            gc.collect()
            if os.path.exists(db_path):
                os.unlink(db_path)

    def test_preprocessing_removes_duplicates_and_missing_values(self):
        df = pd.DataFrame({
            "ph": [6.5, 6.5, None],
            "name": ["A", "A", None],
        })
        cleaned, report = clean_dataframe(df)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(report["missing_after"], 0)

    def test_upload_validation_flags_duplicates_and_missing_cells(self):
        df = pd.DataFrame({"ph": [6.5, None, 6.5]})
        result = validate_dataframe(df)
        self.assertTrue(result["valid"])
        self.assertEqual(result["missing_cells"], 1)
        self.assertEqual(result["duplicate_rows"], 1)

    def test_recommendation_thresholds_are_rule_based(self):
        items = generate_recommendations(water_ph=9.0, dissolved_oxygen=4.0)
        text = " ".join(item["recommendation"] for item in items)
        self.assertIn("pH", text)
        self.assertIn("oxygen", text.lower())

    def test_kmeans_and_regression_have_explicit_sufficiency_limits(self):
        frame = pd.DataFrame({
            "x": list(range(30)),
            "y": [value * 2 + 1 for value in range(30)],
        })
        clustered, metrics, _ = run_kmeans(frame, ["x", "y"], 3)
        self.assertIn("cluster", clustered.columns)
        self.assertIn("Silhouette Score", metrics)
        results, features = train_regression_models(frame, "y")
        self.assertEqual(features, ["x"])
        self.assertEqual(len(results), 3)


if __name__ == "__main__":
    unittest.main()
