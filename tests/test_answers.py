import unittest
from unittest.mock import patch

from agroguard.answers import (
    _ANSWER_CACHE,
    OUT_OF_SCOPE_REPLY,
    _direct_sentence,
    _lookup_query,
    _on_topic,
    answer_from_web,
    first_sentences,
    format_sourced_answer,
    is_agriculture_question,
    route_question,
)


class RouteTests(unittest.TestCase):
    def test_farming_questions_use_the_web(self):
        self.assertEqual(route_question("What fertilizer is best for wheat in India?"), "web")
        self.assertEqual(route_question("When should I sow rice?"), "web")
        self.assertEqual(route_question("How do I control aphids on cotton?"), "web")

    def test_workspace_status_stays_local(self):
        self.assertEqual(route_question("How is soil health looking?"), "status")
        self.assertEqual(route_question("How steady is the water?"), "status")
        self.assertEqual(route_question("What can you help me with?"), "status")

    def test_a_named_subject_is_not_a_status_check(self):
        self.assertEqual(route_question("How is the soil in Kerala?"), "web")
        self.assertEqual(route_question("How is water chestnut cultivated?"), "web")
        self.assertTrue(is_agriculture_question("What is irrigation?"))
        self.assertTrue(is_agriculture_question("What is mulching?"))
        self.assertEqual(_lookup_query("What is the kharif season?"), "kharif season")
        self.assertEqual(_lookup_query("What is urea fertilizer?"), "urea nitrogen fertilizer")
        self.assertEqual(_lookup_query("What is mulching in farming?"), "mulch")
        self.assertEqual(
            _lookup_query("How is water chestnut cultivated?"),
            "water chestnut cultivation",
        )
        self.assertFalse(_on_topic(
            "How is water chestnut cultivated?",
            "The Japanese chestnut was in cultivation before rice.",
        ))
        self.assertFalse(_on_topic(
            "What crops grow in Varanasi?",
            "Narendra Modi has been elected thrice from this constituency.",
            "Varanasi Lok Sabha constituency",
        ))
        self.assertEqual(_lookup_query("common disease in crops"), "plant disease")
        self.assertEqual(
            _lookup_query("What are the common diseases in crops?"),
            "plant disease",
        )
        self.assertIn("control", _lookup_query("How do I control aphids on cotton?"))
        self.assertFalse(_on_topic(
            "common disease in crops",
            "Control of neglected diseases would require funding of between US$2 billion and $3 billion.",
            "Neglected tropical diseases",
        ))
        self.assertTrue(_on_topic(
            "common disease in crops",
            "Plant diseases are diseases in plants caused by pathogens and environmental conditions.",
            "Plant disease",
        ))
        self.assertEqual(_lookup_query("What do fish eat in a pond?"), "commercial fish feed")
        self.assertFalse(_on_topic(
            "What do fish eat in a pond?",
            "Fish ponds are a classical garden feature in the Imperial Palace.",
            "Fish pond",
        ))
        self.assertTrue(_on_topic(
            "What do fish eat in a pond?",
            "Manufactured feeds provide the balanced nutrition needed by farmed fish.",
            "Commercial fish feed",
        ))
        self.assertFalse(_on_topic(
            "How does fertilizer runoff pollute water?",
            "Discover the devastating effects of fertilizer runoff on water quality.",
            "Fertilizer runoff",
        ))
        self.assertFalse(_on_topic(
            "How does fertilizer runoff pollute water?",
            "Fertilization focuses on three main macronutrients: nitrogen, phosphorus, and potassium.",
            "Fertilizer",
        ))
        self.assertFalse(_on_topic(
            "How do I prepare a pond for fish farming?",
            "Finn gives the fish to his pupil to prepare it.",
            "Salmon",
        ))
        self.assertFalse(_on_topic(
            "How do I prepare a pond for fish farming?",
            "Fish ponds are a classical garden feature in the Imperial Palace.",
            "Fish pond",
        ))
        self.assertEqual(
            _lookup_query("How does fertilizer runoff pollute water?"),
            "nutrient pollution",
        )
        self.assertTrue(_on_topic(
            "How does fertilizer runoff pollute water?",
            "Nutrient pollution is a form of water pollution caused by too many nutrients entering the water.",
            "Nutrient pollution",
        ))
        self.assertFalse(_on_topic(
            "How does fertilizer runoff pollute water?",
            "Drainage Nitrates and phosphates, from sewage and agriculture. Silt in runoff from construction sites.",
            "Water pollution",
        ))
        chosen = _direct_sentence("What is irrigation?", [
            "In addition to these uses, irrigation is also employed to protect crops from frost.",
            "Irrigation in agriculture is the practice of applying controlled amounts of water to land.",
        ])
        self.assertIn("practice of applying", chosen)

    def test_greetings_get_a_direct_reply(self):
        self.assertEqual(route_question("hi"), "greeting")
        self.assertEqual(route_question("Hello!"), "greeting")
        self.assertEqual(route_question("hey there"), "greeting")
        self.assertEqual(route_question("hello, when should I sow wheat?"), "web")

    def test_record_requests_stay_on_the_table(self):
        self.assertEqual(route_question("Show the rows"), "records")
        self.assertEqual(route_question("Summarize this dataset"), "records")


class AnswerFormatTests(unittest.TestCase):
    def test_first_sentences_stop_at_three(self):
        text = "One. Two. Three. Four."
        self.assertEqual(first_sentences(text), "One. Two. Three.")

    def test_sourced_answer_keeps_the_fact_and_a_safe_link(self):
        answer = format_sourced_answer(
            "Wheat is sown in the rabi season. October is the usual start.",
            "Wheat",
            "https://en.wikipedia.org/wiki/Wheat",
        )
        self.assertIn("Wheat is sown in the rabi season.", answer)
        self.assertIn("https://en.wikipedia.org/wiki/Wheat", answer)
        self.assertNotIn("median", answer.lower())
        self.assertNotIn("column", answer.lower())

    def test_unsafe_links_are_dropped(self):
        answer = format_sourced_answer(
            "Rice needs standing water during early growth.",
            "Rice",
            "http://example.com/rice",
        )
        self.assertNotIn("example.com", answer)


class WebLookupTests(unittest.TestCase):
    def setUp(self):
        _ANSWER_CACHE.clear()

    def test_wikipedia_passage_is_used_instead_of_a_table(self):
        search = {
            "query": {
                "search": [
                    {
                        "title": "Norman Borlaug",
                        "snippet": "He worked on wheat in India.",
                    },
                    {
                        "title": "Minimum support price (India)",
                        "snippet": "The price is announced before the sowing season for wheat.",
                    },
                    {
                        "title": "Winter wheat",
                        "snippet": "Wheat is planted in autumn in India.",
                    },
                ]
            }
        }
        details = {
            "query": {
                "pages": {
                    "9": {
                        "title": "Norman Borlaug",
                        "extract": "Norman Ernest Borlaug was an American agronomist who studied wheat in India.",
                    },
                    "2": {
                        "title": "Winter wheat",
                        "extract": "Winter wheat is planted from September to November in India. It is harvested in summer.",
                    },
                }
            }
        }

        def fake_fetch(url: str) -> dict:
            if "list=search" in url:
                return search
            return details

        with patch("agroguard.answers._fetch_json", side_effect=fake_fetch):
            answer = answer_from_web("When is wheat sown in India?")

        self.assertIn("September to November", answer)
        self.assertIn("https://en.wikipedia.org/wiki/Winter_wheat", answer)
        self.assertNotIn("Borlaug", answer)
        self.assertNotIn("support price", answer.lower())
        self.assertNotIn("median", answer.lower())
        self.assertNotIn("column", answer.lower())

    def test_missing_source_does_not_invent_table_stats(self):
        with patch("agroguard.answers._fetch_json", side_effect=TimeoutError("slow")), patch(
            "agroguard.answers._fetch_text",
            side_effect=TimeoutError("slow"),
        ):
            answer = answer_from_web("What is a made up crop disease?")
        self.assertIn("couldn't find", answer)
        self.assertNotIn("median", answer.lower())
        self.assertNotIn("mean", answer.lower())

    def test_web_search_is_used_when_wikipedia_has_no_answer(self):
        page = """
        <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ffarmer.example%2Fvaranasi&amp;rut=1">
        Varanasi crops</a>
        <a class="result__snippet">In Varanasi the alluvial soil is ideal for wheat, rice, sugarcane and vegetables.</a>
        """
        with patch("agroguard.answers._fetch_json", side_effect=TimeoutError("slow")), patch(
            "agroguard.answers._fetch_text",
            return_value=page,
        ):
            answer = answer_from_web("What crop is better to cultivate in Varanasi based on the soil?")
        self.assertIn("wheat, rice, sugarcane", answer)
        self.assertIn("https://farmer.example/varanasi", answer)
        self.assertNotIn("couldn't find", answer)
        self.assertNotIn("median", answer.lower())

    def test_who_question_outside_agriculture_stays_in_scope(self):
        answer = answer_from_web("Who is the prime minister of India?")
        self.assertEqual(answer, OUT_OF_SCOPE_REPLY)
        self.assertNotIn("Narendra", answer)
        self.assertNotIn("Pramod", answer)

    def test_place_article_answers_a_crop_question(self):
        search = {
            "query": {
                "search": [
                    {
                        "title": "Rajpur, Varanasi",
                        "snippet": "This area is rich in cropping in Varanasi.",
                    },
                    {
                        "title": "2022 election in Varanasi",
                        "snippet": "A truck was stopped in Varanasi during the election.",
                    },
                ]
            }
        }
        weak = {
            "query": {
                "pages": {
                    "4": {
                        "title": "Rajpur, Varanasi",
                        "extract": "This area is rich in cropping in Varanasi.",
                    }
                }
            }
        }
        article = {
            "query": {
                "pages": {
                    "8": {
                        "title": "Varanasi",
                        "extract": (
                            "Located in the Indo-Gangetic Plains of North India, the land is very fertile "
                            "because low-level floods from the Ganges continually replenish the soil. "
                            "Important agricultural products include betel leaves, langra mangoes and khoa."
                        ),
                    }
                }
            }
        }

        def fake_fetch(url: str) -> dict:
            if "list=search" in url:
                return search
            if "titles=Varanasi" in url and "exintro" not in url:
                return article
            return weak

        with patch("agroguard.answers._fetch_json", side_effect=fake_fetch):
            answer = answer_from_web("What crop is better to cultivate in Varanasi based on the soil?")

        self.assertIn("langra mangoes", answer)
        self.assertIn("fertile", answer)
        self.assertIn("https://en.wikipedia.org/wiki/Varanasi", answer)
        self.assertNotIn("election", answer.lower())

    def test_definition_prefers_the_is_sentence(self):
        search = {
            "query": {
                "search": [
                    {
                        "title": "Erosion",
                        "snippet": "Erosion is the wearing away of soil by water and wind.",
                    }
                ]
            }
        }
        details = {
            "query": {
                "pages": {
                    "1": {
                        "title": "Erosion",
                        "extract": (
                            "On-site impacts include decreases in agricultural productivity "
                            "from the loss of soil. "
                            "Erosion is the wearing away of soil by water and wind."
                        ),
                    }
                }
            }
        }

        def fake_fetch(url: str) -> dict:
            if "list=search" in url:
                return search
            return details

        with patch("agroguard.answers._fetch_json", side_effect=fake_fetch), patch(
            "agroguard.answers._fetch_text",
            return_value="",
        ), patch("agroguard.answer_model.sentence_answers", return_value=True):
            answer = answer_from_web("What is soil erosion?")
        self.assertIn("wearing away of soil", answer)
        self.assertNotIn("On-site impacts", answer)
        self.assertNotIn("couldn't find", answer)

    def test_farming_questions_stay_in_scope(self):
        self.assertTrue(is_agriculture_question("When should I sow wheat in India?"))
        self.assertTrue(is_agriculture_question("ph of any pond for fish farming"))
        self.assertFalse(is_agriculture_question("What is the capital of Japan?"))

    def test_unrelated_questions_stay_on_agriculture(self):
        answer = answer_from_web("What is the capital of Japan?")
        self.assertIn("agriculture and environmental intelligence assistant", answer)
        self.assertNotIn("Tokyo", answer)
        self.assertNotIn("executed", answer.lower())


if __name__ == "__main__":
    unittest.main()
