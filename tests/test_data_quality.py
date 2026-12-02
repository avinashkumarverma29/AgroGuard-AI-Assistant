import unittest
import pandas as pd
from data_quality import analyze_dataset, dataset_summary

class DataQualityTests(unittest.TestCase):
    def test_summary_and_quality(self):
        # Artificial software-test values, not agricultural observations.
        df = pd.DataFrame({
            "soil_ph": [6.5, 7.0, None, 6.5],
            "nitrogen": [40, 50, 60, 40],
            "constant": [1, 1, 1, 1],
        })
        summary = dataset_summary(df)
        self.assertEqual(summary["Total Rows"], 4)
        self.assertEqual(summary["Duplicate Rows"], 1)
        self.assertEqual(summary["Missing Cells"], 1)
        report = analyze_dataset(df)
        constant = report.loc[report["Column"] == "constant", "Constant Column"].iloc[0]
        self.assertTrue(constant)

if __name__ == "__main__":
    unittest.main()
