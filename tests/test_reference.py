import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agroguard.reference_library import SOIL_SOURCE, answer_from_reference


class ReferenceLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        folder = root / "data" / "reference"
        folder.mkdir(parents=True)
        (folder / "soil_health_card_rkvy_2026_27.csv").write_text(
            "Cycle note\n"
            "State,Scheme,Cycle,N_High,N_Medium,N_Low,Zn_Sufficient,Zn_Deficient\n"
            "PUNJAB,Soil Health Card RKVY,2026-27,1,80,1540,100,400\n"
            "BIHAR,Soil Health Card RKVY,2026-27,10,20,30,900,100\n",
            encoding="utf-8",
        )
        self.root = root

    def tearDown(self):
        self.temp.cleanup()

    def test_state_nutrient_answer_uses_the_card_counts(self):
        answer = answer_from_reference(self.root, "What is the nitrogen status in Punjab?")
        self.assertIsNotNone(answer)
        self.assertIn("1,540 low", answer)
        self.assertIn("80 medium", answer)
        self.assertIn(SOIL_SOURCE, answer)
        self.assertNotIn("soil_health_card", answer)
        self.assertNotIn("reference", answer.lower())

    def test_unrelated_question_does_not_use_the_files(self):
        self.assertIsNone(answer_from_reference(self.root, "When should I sow wheat in India?"))
        self.assertIsNone(answer_from_reference(self.root, "hi"))

    def test_an_explanation_does_not_dump_soil_counts(self):
        self.assertIsNone(
            answer_from_reference(self.root, "Why is soil salinity a problem for crops?")
        )
        self.assertIsNone(answer_from_reference(self.root, "What is soil pH?"))

    def test_a_named_state_still_uses_the_card(self):
        answer = answer_from_reference(self.root, "How is the soil in Punjab?")
        self.assertIsNotNone(answer)
        self.assertIn("1,540 low", answer)
        self.assertIn("Punjab", answer)

    def test_paper_answer_names_the_paper_not_the_file(self):
        paragraphs = (
            "Pesticides can run off fields into rivers and harm fish.",
            "Wheat is sown in the rabi season from October to December.",
        )
        with patch("agroguard.reference_library._paper_paragraphs", return_value=paragraphs):
            answer = answer_from_reference(self.root, "How do pesticides harm fish?")
        self.assertIn("harm fish", answer)
        self.assertIn("Toxicology Reports, 2024", answer)
        self.assertNotIn(".pdf", answer)
        self.assertNotIn("October", answer)

    def test_pond_ph_does_not_use_the_pesticide_paper(self):
        paragraphs = (
            "Pesticides are highly toxic to aquatic organisms such as snails, fish, etc.",
        )
        with patch("agroguard.reference_library._paper_paragraphs", return_value=paragraphs):
            answer = answer_from_reference(self.root, "ph of any pond for fish farming")
        self.assertIsNone(answer)

    def test_pond_ph_uses_the_pond_range(self):
        from agroguard.recommendations import answer_pond_question

        answer = answer_pond_question("ph of any pond for fish farming")
        self.assertIn("6.5", answer)
        self.assertIn("8.5", answer)
        self.assertNotIn("Pesticide", answer)

    def test_pond_oxygen_and_nitrate_use_the_configured_checks(self):
        from agroguard.recommendations import answer_pond_question

        oxygen = answer_pond_question("What dissolved oxygen level do fish need in a pond?")
        self.assertIn("5", oxygen)
        self.assertIn("mg/L", oxygen)
        self.assertNotIn("garden", oxygen.lower())
        nitrate = answer_pond_question("What nitrate level is unsafe in pond water?")
        self.assertIn("50", nitrate)
        self.assertIn("mg/L", nitrate)


if __name__ == "__main__":
    unittest.main()
