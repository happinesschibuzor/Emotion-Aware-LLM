import unittest

from chat_utils import parse_response


class ParseResponseTests(unittest.TestCase):
    def test_parses_plain_json(self):
        text = '{"emotion":"joy","response":"That is great!"}'
        self.assertEqual(parse_response(text)["emotion"], "joy")

    def test_parses_markdown_fenced_json(self):
        text = '```json\n{"emotion":"sadness","response":"I am sorry."}\n```'
        self.assertEqual(parse_response(text)["emotion"], "sadness")

    def test_falls_back_to_plain_text(self):
        text = "I am here to help."
        self.assertEqual(parse_response(text), {"response": text})

    def test_rejects_empty_and_non_string_values(self):
        self.assertIsNone(parse_response(""))
        self.assertIsNone(parse_response(None))

    def test_recovers_json_embedded_in_extra_text(self):
        text = 'Here is the result: {"emotion":"joy","response":"That is great!"}'
        self.assertEqual(parse_response(text)["emotion"], "joy")


if __name__ == "__main__":
    unittest.main()
