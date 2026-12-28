import unittest
from generate_summary import build_prompt

class PromptTests(unittest.TestCase):
    def test_prompt_contains_topic(self):
        prompt = build_prompt("fictional monthly grocery budget")
        self.assertIn("fictional monthly grocery budget", prompt)
        self.assertIn("Do not invent exact totals", prompt)

    def test_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            build_prompt("   ")

if __name__ == "__main__":
    unittest.main()
