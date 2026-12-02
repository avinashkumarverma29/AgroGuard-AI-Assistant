import unittest

import pandas as pd

from agroguard.assistant import answer_catalog_question, answer_dataset_question


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "soil_ph": [6.0, 8.0, None],
            "nitrogen": [10, 20, 30],
        })

    def test_summary_does_not_expose_raw_rows(self):
        answer, records = answer_dataset_question(
            "Summarize this dataset",
            self.frame,
            "Test soil source",
            "Observed",
            "Test source note.",
            sampled=True,
        )
        self.assertIsNone(records)
        self.assertIn("bounded sample", answer)
        self.assertIn("mean 20.00", answer)

    def test_raw_records_are_returned_only_when_explicitly_requested(self):
        summary, summary_records = answer_dataset_question(
            "What does this dataset contain?",
            self.frame,
            "Test source",
            "Observed",
            "Test note.",
            sampled=False,
        )
        raw_answer, raw_records = answer_dataset_question(
            "Show the rows",
            self.frame,
            "Test source",
            "Observed",
            "Test note.",
            sampled=False,
        )
        self.assertIsNone(summary_records)
        self.assertIsNotNone(raw_records)
        self.assertEqual(len(raw_records), 3)
        self.assertIn("limited to 100 rows", raw_answer)
        self.assertNotIn("limited to 100 rows", summary)

    def test_explicit_record_requests_respect_configured_display_limit(self):
        answer, records = answer_dataset_question(
            "Show the rows",
            self.frame,
            "Test source",
            "Observed",
            "Test note.",
            sampled=False,
            record_limit=2,
        )
        self.assertEqual(len(records), 2)
        self.assertIn("limited to 2 rows", answer)
        with self.assertRaises(ValueError):
            answer_dataset_question(
                "Show the rows",
                self.frame,
                "Test source",
                "Observed",
                "Test note.",
                sampled=False,
                record_limit=0,
            )

    def test_assistant_does_not_claim_to_make_validated_predictions(self):
        answer, records = answer_dataset_question(
            "Predict yield",
            self.frame,
            "Test source",
            "Observed",
            "Test note.",
            sampled=False,
        )
        self.assertIsNone(records)
        self.assertIn("cannot make a scientifically validated prediction", answer)

    def test_dashboard_question_returns_caveated_aggregate_indicators(self):
        manifest = pd.DataFrame(columns=[
            "domain", "data_type", "source", "geographic_scope", "time_coverage", "notes",
        ])
        uploads = pd.DataFrame()
        answer = answer_catalog_question(
            "What is the overall dashboard status?",
            manifest,
            uploads,
            False,
            {
                "village_count": 12,
                "station_count": 4,
                "soil_score": 80.0,
                "pond_quality": 75.0,
                "high_risk": 2,
                "cards_total": 1000,
            },
        )
        self.assertIn("12", answer)
        self.assertIn("not farm diagnoses", answer)
        self.assertIn("not necessarily ponds", answer)


if __name__ == "__main__":
    unittest.main()
