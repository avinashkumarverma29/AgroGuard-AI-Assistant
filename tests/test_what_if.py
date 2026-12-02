import unittest
from what_if import compare_measurement

class WhatIfTests(unittest.TestCase):
    def test_increase(self):
        result = compare_measurement("soil", "fertilizer_quantity", 100, 120, "kg/ha")
        self.assertEqual(result["direction"], "increased")
        self.assertAlmostEqual(result["percentage_change"], 20)

    def test_zero_baseline(self):
        result = compare_measurement("farming", "fish_density", 0, 10, "fish/m2")
        self.assertIsNone(result["percentage_change"])

    def test_invalid_domain(self):
        with self.assertRaises(ValueError):
            compare_measurement("unknown", "x", 1, 2, "unit")

if __name__ == "__main__":
    unittest.main()
