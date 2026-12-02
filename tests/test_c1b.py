import csv
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parpar.c1 import common, config, prompts  # noqa: E402
from parpar.c1b import driver, paired, summary  # noqa: E402

CONF = Path(__file__).resolve().parents[1] / "configs"


class Configs(unittest.TestCase):
    def test_both_configs_load(self):
        for name in ("c1b_qwen25.json", "c1b_qwen3.json"):
            c = config.load(CONF / name)
            self.assertEqual(c["n_per_lang"], 25); self.assertEqual(c["n_candidates"], 4)
            self.assertFalse(c["bt"]["enabled"]); self.assertTrue(c["judge_flags"])
            self.assertEqual(len(c["langs"]), 13)
            self.assertIn("z4_zs_rerank", c["arms"]); self.assertIn("a2b_fewshot_fixed", c["arms"])
            for cand in driver.candidates(c):  # every candidate has a judge of another family, none is Gemma
                self.assertTrue(any(config.family(j["hf"]) != config.family(cand["hf"]) for j in c["judges"]))
                self.assertNotIn("gemma", cand["hf"].lower())
                self.assertEqual(cand["quant"], "4bit")

    def test_qwen3_thinking_off_and_fallbacks(self):
        c = config.load(CONF / "c1b_qwen3.json")
        self.assertEqual(c["models"][0]["hf"], "Qwen/Qwen3-8B")
        self.assertEqual(c["models"][0]["chat_kwargs"], {"enable_thinking": False})
        self.assertGreaterEqual(len(driver.candidates(c)), 2)

    def test_override_selects_candidate(self):
        c = config.load(CONF / "c1b_qwen3.json")
        ov = driver.override(c, 1, 123)
        self.assertEqual(ov["seed"], 123); self.assertEqual(ov["shard_by"], "lang")
        self.assertEqual(ov["models"][0]["hf"], driver.candidates(c)[1]["hf"])
        c2 = config.load(CONF / "c1b_qwen3.json", ov)
        self.assertEqual(c2["seed"], 123); self.assertEqual(len(c2["models"]), 1)


class Prompts(unittest.TestCase):
    def mk(self, i, span, ref):
        return {"source_sent_id": str(i), "text": f"a [[{span}]] b", "raw_text": f"a {span} b",
                "label": [f"Creative: {ref}", "Minimal: "]}

    def test_strict_instruction_precedes_sentence(self):
        t = prompts.rewrite("FR", "Il prend la mouche", strict=True)
        self.assertIn("must not contain any word of the idiom", t)
        self.assertTrue(t.endswith("Sentence: Il prend la mouche"))
        self.assertNotIn("must not contain", prompts.rewrite("FR", "x"))

    def test_clean_shot_filter(self):
        ban = config.DEFAULTS["ban"]
        keep = self.mk(1, "mouche", "il se fache vite")       # idiom removed
        bad = self.mk(2, "chaussette", "il perd sa chaussette")  # idiom word kept
        self.assertTrue(prompts.clean_shot(keep, "creative", "FR", ban))
        self.assertFalse(prompts.clean_shot(bad, "creative", "FR", ban))
        pool = [keep, bad] + [self.mk(10 + i, f"zorglub{i}", f"phrase neutre {i}") for i in range(6)]
        item = self.mk(99, "autre", "x")
        plain = prompts.pick_shots(item, pool, 8, 1, "creative")
        clean = prompts.pick_shots(item, pool, 8, 1, "creative", lang="FR", ban_cfg=ban)
        self.assertIn("2", [s["source_sent_id"] for s in plain])
        self.assertNotIn("2", [s["source_sent_id"] for s in clean])
        conv = prompts.rewrite_conv("FR", item, clean[:2], "creative", strict=True)
        self.assertTrue(all("must not contain" in c["content"] for c in conv if c["role"] == "user"))

    def test_judge_flag_prompts(self):
        self.assertIn("Polish", prompts.judge_lang_conv("PL", "zdanie")[0]["content"])
        self.assertIn("still contain the idiom", prompts.judge_mwe_conv("PL", "a", "b", "c d")[0]["content"])


class Deadline(unittest.TestCase):
    def test_past_deadline(self):
        os.environ.pop("C1B_TEST_DL", None)
        self.assertFalse(common.past_deadline("C1B_TEST_DL"))
        os.environ["C1B_TEST_DL"] = str(time.time() - 5)
        self.assertTrue(common.past_deadline("C1B_TEST_DL"))
        os.environ["C1B_TEST_DL"] = str(time.time() + 500)
        self.assertFalse(common.past_deadline("C1B_TEST_DL"))
        os.environ["C1B_TEST_DL"] = "garbage"
        self.assertFalse(common.past_deadline("C1B_TEST_DL"))
        del os.environ["C1B_TEST_DL"]


class Paired(unittest.TestCase):
    def test_cluster_diffs_average_over_seeds(self):
        a = {("FR", "1"): [60.0, 80.0], ("FR", "2"): [50.0], ("PL", "1"): [10.0]}
        b = {("FR", "1"): [50.0, 50.0], ("FR", "3"): [0.0], ("PL", "1"): [10.0]}
        d = paired.cluster_diffs(a, b)
        self.assertEqual(d["FR"], [20.0]); self.assertEqual(d["PL"], [0.0])  # only sentences present in both
        self.assertEqual(paired.macro(d), 10.0)

    def test_bootstrap_detects_clear_gain_and_no_gain(self):
        per = {"FR": [10.0 + (i % 3) for i in range(30)], "PL": [8.0 + (i % 2) for i in range(30)]}
        est, lo, hi, n, nl = paired.bootstrap(per, reps=300)
        self.assertGreater(lo, 0); self.assertTrue(paired.verdict(lo)); self.assertEqual((n, nl), (60, 2))
        noise = {"FR": [(-1) ** i * 5.0 for i in range(30)]}
        est, lo, hi, *_ = paired.bootstrap(noise, reps=300)
        self.assertLessEqual(lo, 0); self.assertFalse(paired.verdict(lo))
        self.assertFalse(paired.verdict(float("nan")))

    def test_empty(self):
        self.assertEqual(paired.bootstrap({})[3], 0)


def _write_run(root, seed, model, arm_scores):
    """arm_scores: {arm: {lang: [bert per sentence]}} -> persent.json + metrics.csv MACRO rows."""
    sd = Path(root) / f"seed{seed}"
    for arm, langs in arm_scores.items():
        for lang, vals in langs.items():
            d = sd / model / arm / lang
            d.mkdir(parents=True)
            (d / "persent.json").write_text(json.dumps({"gate": [v > 0 for v in vals], "sim": [0.9] * len(vals),
                                                        "bert": vals, "sids": [f"{lang}{i}" for i in range(len(vals))]}))
    with open(sd / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "arm", "lang", "gate_pass", "richness", "evenness", "entropy", "wrong_lang_lid218",
                    "garbage_rate", "copy_rate", "sim_to_src", "judge_manual", "judge_wrong_lang", "judge_mwe_present"])
        for arm in arm_scores:
            w.writerow([model, arm, "MACRO", 0.6, 100, 0.9, 4.0, 0.01, 0.0, 0.0, 0.9, 95.0, 0.02, 0.3])


class Summary(unittest.TestCase):
    def test_kill_and_continue(self):
        with tempfile.TemporaryDirectory() as t:
            vals = lambda base: {"FR": [base + (i % 4) for i in range(20)], "PL": [base + (i % 3) for i in range(20)]}
            for seed in (42, 123):
                _write_run(t, seed, "qwen2.5-7b", {"a2_fewshot": vals(40.0), "z4_zs_rerank": vals(55.0),
                                                   "a1_zeroshot": vals(50.0)})
            s = summary.summarize(t, reps=200)
            self.assertEqual(s["seeds"], [42, 123])
            self.assertEqual(s["kill_decision"]["status"], "continue")
            self.assertAlmostEqual(s["table"]["a2_fewshot"]["gated_bertscore_mean"], 41.0, delta=1.0)
            self.assertIn("a1_zeroshot", s["c1_reproduction_check"])
            md = summary.to_markdown(s)
            self.assertIn("Kill criterion: continue", md); self.assertIn("richness", md)
        with tempfile.TemporaryDirectory() as t:
            vals = lambda base: {"FR": [base + (i % 4) for i in range(20)]}
            _write_run(t, 42, "m", {"a2_fewshot": vals(50.0), "z4_zs_rerank": vals(50.0)})
            s = summary.summarize(t, reps=200)
            self.assertEqual(s["kill_decision"]["status"], "kill")
        with tempfile.TemporaryDirectory() as t:
            _write_run(t, 42, "m", {"a2_fewshot": {"FR": [1.0, 2.0]}})
            self.assertEqual(summary.summarize(t, reps=50)["kill_decision"]["status"], "undetermined")
        with tempfile.TemporaryDirectory() as t:
            self.assertIn("error", summary.summarize(t))


class SmokeCheck(unittest.TestCase):
    def test_reports_missing_arm(self):
        cfg = {"arms": ["a1_zeroshot", "z4_zs_rerank"], "judge_flags": True}
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(driver.smoke_check(cfg, t), ["metrics.csv missing"])
            with open(Path(t) / "metrics.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model", "arm", "lang", "gated_bertscore", "judge_manual", "judge_wrong_lang"])
                w.writerow(["m", "a1_zeroshot", "MACRO", "50", "95", "0.0"])
            probs = driver.smoke_check(cfg, t)
            self.assertEqual(probs, ["m/z4_zs_rerank: no scored rows"])


if __name__ == "__main__":
    unittest.main()


class GeneratePhaseStub(unittest.TestCase):
    """Runs gen.generate_phase with a fake model, embedder and language ID on synthetic sentences (no downloads)."""

    def setUp(self):
        import numpy as np
        from parpar import data
        from parpar.c1 import gen
        self.gen, self.data, self.np = gen, data, np
        calls = self.calls = []

        class Tok:
            def encode(self, s, add_special_tokens=False):
                s = s.strip()
                return [hash(s[i:i + 3]) % 1000 + 1 for i in range(0, len(s), 3)] if s else []

            def decode(self, ids):
                return "xxx"

        class FakeChat:
            def __init__(s, spec):
                s.tok, s.load_s = Tok(), 0.0

            def probe(s):
                return True, "ok"

            def unload(s):
                pass

            def generate(s, convs, max_new_tokens=96, sample=False, n=1, bans=None, **kw):
                calls.append((len(convs), sample, n, bool(bans), convs[0][-1]["content"][:30]))
                return [[f"paraphrase {i} {j} nouveau" for j in range(n if sample else 1)] for i in range(len(convs))]

        class FakeEmb:
            def __init__(s, hf): pass

            def encode(s, texts):
                return np.array([[1.0, 0.0]] * len(list(texts)))

        class FakeLid:
            def __init__(s, b): s.requested, s.backend = b, "script"

            def wrong(s, t, lang): return False

        self.saved = (gen.Chat, gen.Embedder, gen.LangID, gen.common.gating, gen.common.sample_items,
                      data.validate_predictions)
        gen.Chat, gen.Embedder, gen.LangID = FakeChat, FakeEmb, FakeLid
        gen.common.gating = lambda models: {m["name"]: {"gated": None} for m in models}
        mk = lambda lang, i: {"source_sent_id": f"{lang}{i}", "text": f" il [[prend]] [[mouche{i}]] ",
                              "raw_text": f"il prend mouche{i}", "label": ["Creative: il se fache", "Minimal: il s'enerve"]}
        gen.common.sample_items = lambda cfg, lang: ([mk(lang, i) for i in range(3)], [mk(lang, i) for i in range(12)])
        data.validate_predictions = lambda pred, blind=None: []

    def tearDown(self):
        g = self.gen
        g.Chat, g.Embedder, g.LangID, g.common.gating, g.common.sample_items = self.saved[:5]
        self.data.validate_predictions = self.saved[5]
        os.environ.pop("C1B_GEN_DEADLINE", None)

    def cfg(self, **over):
        base = {"langs": ["FR", "PL", "SV"], "calib": {"enabled": False}, "idiom_source": "gold", "shard_by": "lang"}
        return config.load(CONF / "c1b_qwen25.json", {**base, **over})

    def test_all_arms_written_and_language_sharded(self):
        cfg = self.cfg()
        with tempfile.TemporaryDirectory() as t:
            self.gen.generate_phase(cfg, t, shard=(0, 2))   # languages 0 and 2: FR, SV
            m = Path(t) / "qwen2.5-7b"
            for arm in cfg["arms"]:
                self.assertTrue(common.done(m / arm / "FR"), arm)
                self.assertTrue(common.done(m / arm / "SV"), arm)
                self.assertFalse((m / arm / "PL").exists(), arm)
            pool = json.loads((m / "z4_zs_rerank" / "FR" / "pool.json").read_text())
            self.assertIsNone(pool[0]["cands"][0]["bt"])       # back-translation off
            self.assertEqual(len(pool[0]["cands"]) > 1, True)
            self.assertFalse((m / "a4_rerank").exists())
            # zero-shot arms carry no example turns; few-shot arms carry 5 (11 messages) -> checked via calls
            self.assertTrue(any(c[1] and c[2] == 4 for c in self.calls))   # 4 sampled candidates
            # no translation call when bt is off
            self.assertFalse(any("Translate" in c[4] for c in self.calls))

    def test_resume_skips_done_arms(self):
        cfg = self.cfg(langs=["FR"])
        with tempfile.TemporaryDirectory() as t:
            self.gen.generate_phase(cfg, t, shard=(0, 1))
            n = len(self.calls)
            self.gen.generate_phase(cfg, t, shard=(0, 1))
            self.assertEqual(len(self.calls), n)  # second pass: nothing regenerated

    def test_deadline_stops_new_arms(self):
        os.environ["C1B_GEN_DEADLINE"] = str(time.time() - 1)
        cfg = self.cfg(langs=["FR"])
        with tempfile.TemporaryDirectory() as t:
            self.gen.generate_phase(cfg, t, shard=(0, 1))
            self.assertEqual(self.calls, [])
            st = json.loads((Path(t) / "model_status_0.json").read_text())
            self.assertIn("stopped_at_deadline", st["qwen2.5-7b"])
