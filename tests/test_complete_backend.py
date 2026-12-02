import os
import tempfile
import unittest
import gc
from pathlib import Path

import pandas as pd

from agroguard.database import AgroDatabase
from agroguard.data_catalog import load_dataset_manifest, resolve_registered_csv
from agroguard.data_io import (
    validate_column_types,
    validate_expected_units,
)
from agroguard.model_store import ModelStore
from agroguard.preprocessing import (
    engineer_features,
    identify_outliers,
)
from agroguard.recommendations import generate_recommendations
from agroguard.ml.yield_prediction import train_yield_models
from agroguard.ml.pond_risk import train_pond_risk_model
from agroguard.ml.clustering import cluster_records
from agroguard.ml.classifiers import build_classifier_comparison
from agroguard.ml.pond_risk import derive_pond_risk_label
from agroguard.data_io import (
    describe_columns,
    identify_available_fields,
    normalize_column_name,
)
from agroguard.data_dictionary import get_data_dictionary
from agroguard.reports import dataframe_csv_report
from agroguard.data_io import read_upload, MAX_UPLOAD_BYTES


class CompleteBackendTests(unittest.TestCase):
    def test_upload_rejects_unsupported_and_oversized_files(self):
        with self.assertRaises(ValueError):
            read_upload("malware.exe", b"malicious")
        with self.assertRaises(ValueError):
            read_upload("large.csv", b"x" * (MAX_UPLOAD_BYTES + 1))
        with self.assertRaises(ValueError):
            read_upload("empty.csv", b"")
    def test_csv_export_neutralizes_spreadsheet_formulas(self):
        df = pd.DataFrame({
            "name": ["=SUM(A1:A2)", "+cmd", "@sum", "normal"],
        })
        exported = dataframe_csv_report(df, "formula_test").decode("utf-8")
        self.assertIn("'=SUM(A1:A2)", exported)
        self.assertIn("'+cmd", exported)
        self.assertIn("'@sum", exported)
        self.assertIn("normal", exported)
    def test_dataset_field_identification_and_dictionary(self):
        df = pd.DataFrame({
            "farm_id": ["A1", "A2"],
            "soil_ph": [6.5, 7.2],
            "dissolved_oxygen": [6.0, 5.5],
            "fertilizer_quantity": [100, 120],
        })
        matches = identify_available_fields(df)
        self.assertEqual(matches["farm_id"], "farm_id")
        self.assertEqual(matches["soil_ph"], "soil_ph")
        self.assertEqual(matches["dissolved_oxygen"], "dissolved_oxygen")
        description = describe_columns(df)
        self.assertIn("Detected Type", description.columns)
        dictionary = get_data_dictionary()
        required_fields = {
            "farm_id", "pond_id", "nitrogen", "soil_ph", "water_ph",
            "dissolved_oxygen", "fertilizer_quantity", "fish_yield",
        }
        self.assertTrue(required_fields.issubset(set(dictionary["Field"])))
        self.assertEqual(normalize_column_name("  Soil pH "), "soil_ph")
    def test_domain_database_tables_exist(self):
        handle, path = tempfile.mkstemp(suffix=".db")
        os.close(handle)
        db = None
        try:
            db = AgroDatabase(Path(path))
            counts = db.table_counts()
            expected = {
                "farms", "ponds", "soil_records", "water_quality_records",
                "fertilizer_usage", "fish_farming_records",
                "water_chestnut_farming_records", "prediction_history",
                "recommendations", "app_settings", "saved_reports",
            }
            self.assertTrue(expected.issubset(counts))
            farm_id = db.insert_farm(name="Test farm", state="Test state")
            pond_id = db.insert_pond(name="Test pond", state="Test state")
            db.insert_soil_record(farm_id=farm_id, ph=7.0, nitrogen=40)
            db.insert_water_record(pond_id=pond_id, ph=7.2, dissolved_oxygen=6)
            db.save_prediction("yield", "yield", {"nitrogen": 40}, {"yield": 12})
            self.assertGreater(db.table_counts()["prediction_history"], 0)
        finally:
            del db
            gc.collect()
            if os.path.exists(path):
                os.unlink(path)

    def test_recent_results_include_analysis_predictions_and_recommendations(self):
        handle, path = tempfile.mkstemp(suffix=".db")
        os.close(handle)
        db = None
        try:
            db = AgroDatabase(Path(path))
            db.save_analysis("regression", "yield", {"Linear Regression": {"RMSE": 1.2}})
            db.save_prediction("yield", "yield", {"nitrogen": 40}, {"yield": 12})
            db.save_recommendation("Soil", {"pH": 8.5}, "Review soil pH.")

            results = db.list_recent_results(limit=3)
            self.assertEqual(len(results), 3)
            self.assertEqual(
                set(results["result_type"]),
                {"Model analysis", "Prediction", "Recommendation"},
            )
            self.assertEqual(len(db.list_recent_results(limit=2)), 2)
            with self.assertRaises(ValueError):
                db.list_recent_results(limit=0)
        finally:
            del db
            gc.collect()
            if os.path.exists(path):
                os.unlink(path)

    def test_registered_dataset_paths_are_scoped_to_processed_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "datasets" / "processed"
            processed.mkdir(parents=True)
            registered = processed / "soil.csv"
            registered.write_text("state,value\nA,1\n", encoding="utf-8")
            outside = root / "datasets" / "other.csv"
            outside.write_text("value\n1\n", encoding="utf-8")
            manifest_path = root / "datasets" / "dataset_manifest.csv"
            manifest_path.write_text(
                "relative_path,domain,data_type,source,notes\n"
                "datasets/processed/soil.csv,soil,observed,test,fixture\n",
                encoding="utf-8",
            )

            manifest = load_dataset_manifest(root)
            self.assertEqual(len(manifest), 1)
            self.assertEqual(
                resolve_registered_csv(root, "datasets/processed/soil.csv"),
                registered,
            )
            with self.assertRaises(ValueError):
                resolve_registered_csv(root, "datasets/other.csv")

    def test_type_unit_and_outlier_validation(self):
        df = pd.DataFrame({
            "ph": [6.5, 7.0, "bad", 8.0],
            "dissolved_oxygen": [6.0, 7.0, 8.0, 1000.0],
            "date": ["2024-01-01", "2024-01-02", "invalid", "2024-01-04"],
        })
        types = validate_column_types(
            df,
            numeric_columns=["dissolved_oxygen"],
            date_columns=["date"],
        )
        self.assertFalse(types["valid"])
        units = validate_expected_units(df, {"ph": "invalid-unit"})
        self.assertFalse(units["valid"])
        outliers, summary = identify_outliers(df, ["dissolved_oxygen"], "iqr")
        self.assertGreaterEqual(len(outliers), 1)
        self.assertIn("dissolved_oxygen", summary)

    def test_feature_engineering_adds_named_features(self):
        df = pd.DataFrame({
            "ph": [5.5, 7.0],
            "dissolved oxygen": [4.0, 8.0],
            "nitrate": [55.0, 10.0],
            "ammonia": [0.8, 0.1],
        })
        engineered, created = engineer_features(df)
        self.assertIn("low_dissolved_oxygen", created)
        self.assertIn("nitrate_above_configured_50", created)
        self.assertEqual(int(engineered["low_dissolved_oxygen"].sum()), 1)

    def test_configurable_recommendations_include_source(self):
        items = generate_recommendations(
            soil_ph=9.0,
            dissolved_oxygen=4.0,
            turbidity=80.0,
        )
        self.assertTrue(items)
        for item in items:
            self.assertIn("source", item)

    def test_yield_metrics_and_model_store(self):
        with tempfile.TemporaryDirectory() as directory:
            frame = pd.DataFrame({
                "nitrogen": list(range(30)),
                "rainfall": [800 + value for value in range(30)],
                "yield": [10 + value * 0.5 for value in range(30)],
            })
            store = ModelStore(Path(directory))
            result = train_yield_models(
                frame,
                "yield",
                model_store=store,
            )
            self.assertIn("MAE", result["results"][result["best_model"]])
            self.assertIn("MSE", result["results"][result["best_model"]])
            self.assertIn("RMSE", result["results"][result["best_model"]])
            self.assertIn("R2", result["results"][result["best_model"]])
            self.assertTrue(store.exists("yield_prediction"))

    def test_pond_classification_metrics_and_clustering(self):
        frame = pd.DataFrame({
            "Potential of Hydrogen (pH)": [7.0, 7.2, 7.4, 8.0, 9.0, 6.0, 7.1, 7.3, 7.5, 7.7,
                                               7.2, 7.4, 7.6, 7.8, 8.1, 6.2, 7.0, 7.3, 7.6, 7.9],
            "Dissolved oxygen (mg/L)": [6.0, 6.2, 6.4, 5.8, 4.0, 4.2, 6.5, 6.7, 6.9, 6.1,
                                        6.3, 6.5, 6.7, 5.9, 5.7, 4.1, 6.2, 6.4, 6.6, 6.8],
            "Temperature (C)": [24.0, 25.0, 24.5, 26.0, 28.0, 27.0, 24.0, 25.5, 24.8, 25.2,
                                24.2, 25.4, 24.7, 26.2, 28.1, 27.2, 24.1, 25.3, 24.9, 25.1],
            "Nitrate (mg/L)": [10.0, 12.0, 11.0, 15.0, 55.0, 52.0, 9.0, 11.5, 10.5, 12.5,
                                11.2, 12.2, 10.8, 15.5, 56.0, 53.0, 9.5, 11.8, 10.2, 12.8],
        })
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            result = train_pond_risk_model(frame, model_store=store)
            metrics = result["metrics"]
            self.assertIn("Logistic Regression", metrics)
            self.assertIn("Decision Tree", metrics)
            self.assertIn("Random Forest", metrics)
            for model_metrics in metrics.values():
                self.assertIn("Accuracy", model_metrics)
                self.assertIn("Precision", model_metrics)
                self.assertIn("Recall", model_metrics)
                self.assertIn("F1", model_metrics)
                self.assertIn("Confusion Matrix", model_metrics)
            clustered = cluster_records(
                frame,
                ["Potential of Hydrogen (pH)", "Dissolved oxygen (mg/L)"],
                3,
                store,
            )
            self.assertIn("Silhouette Score", clustered)
            self.assertIn("cluster", clustered["clustered"].columns)
            comparison_frame = frame.copy()
            comparison_frame["pond_risk"] = derive_pond_risk_label(frame)
            comparison = build_classifier_comparison(
                comparison_frame,
                "pond_risk",
                excluded_features=[
                    "Potential of Hydrogen (pH)",
                    "Dissolved oxygen (mg/L)",
                ],
            )
            self.assertIn(comparison["best_model"], comparison["results"])
            for result in comparison["results"].values():
                self.assertIn("CV F1", result)
                self.assertIn("Confusion Matrix", result)


if __name__ == "__main__":
    unittest.main()
