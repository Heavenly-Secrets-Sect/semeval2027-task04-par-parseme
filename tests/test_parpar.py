import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parpar import data, generate, metrics  # noqa: E402

BLIND = [{"source_sent_id": "a", "raw_text": "x y"}, {"source_sent_id": "b", "raw_text": "z"}]


class Validate(unittest.TestCase):
    def test_ok(self):
        pred = [{"source_sent_id": "a", "prediction": "p"}, {"source_sent_id": "b", "prediction": "q"}]
        self.assertEqual(data.validate_predictions(pred, BLIND), [])

    def test_errors(self):
        self.assertTrue(data.validate_predictions({"a": 1}))
        self.assertTrue(data.validate_predictions([{"source_sent_id": "a"}]))
        bad = [{"source_sent_id": "b", "prediction": " "}, {"source_sent_id": "a", "prediction": "p"}]
        errs = data.validate_predictions(bad, BLIND)
        self.assertTrue(any("empty" in e for e in errs) and any("order" in e for e in errs))

    def test_sample_deterministic(self):
        items = list(range(50))
        self.assertEqual(data.sample(items, 5), data.sample(items, 5))
        self.assertEqual(len(data.sample(items, 5)), 5)
        self.assertEqual(data.sample(items, 0), items)


class Shim(unittest.TestCase):
    def test_diversity_formulas(self):
        m = metrics._make_shim()
        g = m.create_empty_graph(0, 0)
        for c in (3, 1, 1, 1):
            m.add_node(g, c)
        p = [.5, 1 / 6, 1 / 6, 1 / 6]
        h = -sum(x * math.log(x) for x in p)
        self.assertAlmostEqual(m.individual_measure(g, m.DF_ENTROPY_SHANNON_WEAVER)[0], h)
        self.assertEqual(m.individual_measure(g, m.DF_INDEX_RICHNESS)[0], 4)
        self.assertAlmostEqual(m.individual_measure(g, m.DF_INDEX_SHANNON_EVENNESS)[0], h / math.log(4))


class Generate(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(generate.clean('\n"Il part."\nNote: ...', "f"), "Il part.")
        self.assertEqual(generate.clean("Sentence: Ok.", "f"), "Ok.")
        self.assertEqual(generate.clean("  \n ", "fallback"), "fallback")

    def test_copy(self):
        self.assertEqual(generate.copy_baseline(BLIND, "FR"), ["x y", "z"])


if __name__ == "__main__":
    unittest.main()
