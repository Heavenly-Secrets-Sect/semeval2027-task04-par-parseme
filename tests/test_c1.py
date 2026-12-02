import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parpar.c1 import ban, config, idiom, langid, prompts, rerank, stats  # noqa: E402

CFG = {"ban": config.DEFAULTS["ban"], "rerank": config.DEFAULTS["rerank"]}


class StubTok:
    """Whitespace-ish tokenizer: ' w' -> one piece per 3 chars, so first pieces are 3 letters."""
    def encode(self, s, add_special_tokens=False):
        s = s.strip()
        return [hash(s[i:i + 3]) % 10_000 + 1 for i in range(0, len(s), 3)] if s else []

    def decode(self, ids):
        return "x" * 3


class Idiom(unittest.TestCase):
    TEXT = " Il [[prend]] la [[mouche]] ."

    def test_gold_span(self):
        self.assertEqual(idiom.gold_span_tokens(self.TEXT), ["prend", "mouche"])
        self.assertEqual(idiom.gold_span_text(self.TEXT, "FR"), "prend ... mouche")

    def test_parse_extraction(self):
        p = idiom.parse_extraction('ok {"idiom": "prend la mouche", "words": ["prendre", "mouche"]} x')
        self.assertEqual(p["words"], ["prendre", "mouche"])
        self.assertIsNone(idiom.parse_extraction("no json"))
        self.assertIsNone(idiom.parse_extraction('{"idiom": ""}'))

    def test_absence_all_content_forms(self):
        forms = idiom.content_forms(["prend", "prendre", "mouche", "la"], "FR", CFG["ban"])
        self.assertEqual(forms, ["prend", "prendre", "mouche"])  # "la" too short
        self.assertTrue(idiom.present("Il prenait la mouche", forms, "FR"))   # inflection via stem
        self.assertTrue(idiom.present("Les mouches volent", forms, "FR"))
        self.assertFalse(idiom.present("Il se fâche vite", forms, "FR"))
        self.assertTrue(idiom.present("楽しく遊ぶ", ["楽しく"], "JA"))
        self.assertTrue(idiom.present("והמוצא", ["מוצא"], "HE"))             # attached clitic

    def test_f1(self):
        self.assertAlmostEqual(idiom.span_f1(["prend", "mouche"], ["prend", "mouche"], "FR"), 1.0)
        self.assertEqual(idiom.span_f1(["x"], ["prend", "mouche"], "FR"), 0.0)

    def test_idiom_key_for_leakage(self):
        self.assertEqual(idiom.idiom_key(" a [[Prend]] b [[mouche.]]"), "prend mouche")


class Shots(unittest.TestCase):
    def test_excludes_self_and_same_idiom(self):
        mk = lambda i, span: {"source_sent_id": str(i), "text": f"a [[{span}]]", "raw_text": f"a {span}",
                              "label": [f"Creative: p{i}", "Minimal: "]}
        pool = [mk(i, f"w{i % 3}") for i in range(12)]
        item = pool[0]
        shots = prompts.pick_shots(item, pool, 5, 42, "creative")
        self.assertEqual(len(shots), 5)
        self.assertTrue(all(s["source_sent_id"] != "0" and "w0" not in s["text"] for s in shots))
        self.assertEqual(shots, prompts.pick_shots(item, pool, 5, 42, "creative"))  # deterministic
        conv = prompts.rewrite_conv("FR", item, shots, "creative")
        self.assertEqual(len(conv), 11)
        self.assertNotIn("Idiom to remove", conv[-1]["content"])
        conv3 = prompts.rewrite_conv("FR", item, shots, "creative", span="w0")
        self.assertIn("Idiom to remove: w0", conv3[-1]["content"])

    def test_ref_fallback(self):
        self.assertEqual(prompts.ref_of({"label": ["Creative: ", "Minimal: m"]}, "creative"), "m")
        self.assertIsNone(prompts.ref_of({"label": ["Creative: "]}, "creative"))


class Ban(unittest.TestCase):
    def test_short_first_piece_uses_pair(self):
        class T(StubTok):
            def decode(self, ids):
                return "mu"  # first piece only 2 letters
        b = ban.build_ban(T(), ["musique"], "", "FR", config.DEFAULTS["ban"])
        self.assertEqual(b["single"], set())
        self.assertTrue(b["pair"])

    def test_single_and_protect(self):
        b = ban.build_ban(StubTok(), ["musique"], "", "FR", config.DEFAULTS["ban"])
        self.assertTrue(b["single"])
        b2 = ban.build_ban(StubTok(), ["musique"], "La musique et la musical", "FR", config.DEFAULTS["ban"])
        self.assertTrue(b2["single"] <= b["single"])

    def test_processor(self):
        import torch
        bans = [{"single": {2}, "pair": {5: {7}}}, None]
        proc = ban.BanProcessor(bans, n_return=2)
        scores = torch.zeros(4, 10)
        ids = torch.tensor([[1, 5], [1, 3], [1, 5], [1, 5]])
        out = proc(ids, scores)
        self.assertLess(out[0, 2], -1e30); self.assertLess(out[0, 7], -1e30)
        self.assertLess(out[1, 2], -1e30); self.assertEqual(out[1, 7], 0)
        self.assertEqual(out[2, 2], 0); self.assertEqual(out[3, 7], 0)


class Rerank(unittest.TestCase):
    def cand(self, text, sim=0.9, bt=0.9, lang_ok=True, absent=True):
        return dict(text=text, sim=sim, bt=bt, lang_ok=lang_ok, absent=absent)

    def test_filters_and_choice(self):
        src = "Il prend la mouche"
        cands = [self.cand(src), self.cand("Il se fâche", sim=0.5), self.cand("Il s'énerve vite", sim=0.8),
                 self.cand("Il se met en colère", sim=0.85), self.cand("Il prend mouche", absent=False, sim=0.99),
                 self.cand("It gets angry", lang_ok=False, sim=0.9)]
        i, info = rerank.select(cands, src, "FR", Counter(), CFG)
        self.assertEqual(cands[i]["text"], "Il se met en colère")
        self.assertFalse(info["fallback"])

    def test_diversity_prefers_unused_words(self):
        src = "Il prend la mouche"
        a, b = self.cand("Il s'énerve", sim=0.80), self.cand("Il se fâche", sim=0.80)
        used = Counter({"s'énerve": 5, "énerve": 5})
        i, _ = rerank.select([a, b], src, "FR", used, CFG)
        self.assertEqual(i, 1)
        j, _ = rerank.select([a, b], src, "FR", used, CFG, use_div=False)
        self.assertEqual(j, 0)  # tie -> first

    def test_fallback_flag(self):
        i, info = rerank.select([self.cand("x y z w a b c d", sim=0.1)], "src sentence here", "FR", Counter(), CFG)
        self.assertTrue(info["fallback"]); self.assertEqual(i, 0)

    def test_degenerate(self):
        self.assertTrue(rerank.degenerate("!!!!", "Il part"))
        self.assertTrue(rerank.degenerate("a b a b a b a b a b a b", "a b a b a b a b a b a b"))
        self.assertFalse(rerank.degenerate("Il s'en va", "Il part"))


class Stats(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(stats.auc([3, 4], [1, 2]), 1.0)
        self.assertEqual(stats.auc([1, 2], [3, 4]), 0.0)
        self.assertEqual(stats.auc([1], [1]), 0.5)

    def test_manual(self):
        self.assertEqual(stats.manual_score(3, 3, 3), 100)
        self.assertEqual(stats.manual_score(0, 3, 3), 50 * 0 + (0 + 3 + 3) / 4 / 3 * 100)


class LangID(unittest.TestCase):
    def test_script_fallback(self):
        l = langid.LangID("script")
        self.assertFalse(l.wrong("Il part demain", "FR"))
        self.assertTrue(l.wrong("Il part demain", "KA"))
        self.assertTrue(l.wrong("这是中文", "UK"))
        self.assertFalse(l.wrong("楽しく遊ぶ", "JA"))
        self.assertFalse(l.wrong("שלום עולם", "HE"))
        self.assertTrue(l.wrong("שלום עולם", "FA"))


class Config(unittest.TestCase):
    def test_load_configs(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        c = config.load(root / "c1_fewshot_ban_rerank.json")
        self.assertEqual(len(c["models"]), 1); self.assertEqual(len(c["langs"]), 13)  # v4: one generator
        self.assertEqual(c["n_per_lang"], 25); self.assertEqual(c["n_candidates"], 4)
        self.assertFalse(c["steering"]["enabled"])
        self.assertFalse(any(config.is_steer(a) for a in c["arms"]))
        s = config.load(root / "c1_smoke.json")
        self.assertTrue(any(config.is_steer(a) for a in s["arms"]))
        self.assertEqual(config.steer_alpha("a5_steer_a0.25"), 0.25)

    def test_judge_family_differs(self):
        c = config.load(Path(__file__).resolve().parents[1] / "configs" / "c1_fewshot_ban_rerank.json")
        for m in c["models"]:
            self.assertTrue(any(config.family(j["hf"]) != config.family(m["hf"]) for j in c["judges"]))


if __name__ == "__main__":
    unittest.main()
