import unittest

from agroguard.answer_model import answer_probability, save_reader, sentence_answers


class AnswerModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        save_reader()

    def test_reader_keeps_the_sentence_that_answers(self):
        self.assertGreater(
            answer_probability(
                "ph of any pond for fish farming",
                "For fish farming, keep a pond between pH 6.5 and 8.5.",
            ),
            answer_probability(
                "ph of any pond for fish farming",
                "Pesticides are highly toxic to aquatic organisms such as snails, fish, etc.",
            ),
        )
        self.assertTrue(sentence_answers(
            "When should I sow wheat in India?",
            "Winter wheat is planted from September to November in India.",
        ))
        self.assertFalse(sentence_answers(
            "When should I sow wheat in India?",
            "Wheat yields rose in India after new seed varieties spread.",
        ))
        self.assertTrue(sentence_answers(
            "Who is the prime minister of India?",
            "The incumbent Prime Minister of India is Narendra Modi.",
        ))
        self.assertFalse(sentence_answers(
            "Who is the prime minister of India?",
            "The prime minister of India is the head of government.",
        ))


if __name__ == "__main__":
    unittest.main()
