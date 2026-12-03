import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parpar.c1 import common, config, hints, langid, prompts  # noqa: E402
from parpar.c1c import driver, mp, summary  # noqa: E402

CONF = Path(__file__).resolve().parents[1] / "configs"
WEAK = ["HE", "RO", "FR"]


class Configs(unittest.TestCase):
    def test_both_load(self):
        s1, s2 = config.load(CONF / "c1c_s1.json"), config.load(CONF / "c1c_s2.json")
        self.assertEqual(s1["n_candidates"], 8); self.assertEqual(s2["n_candidates"], 4)
        for c in (s1, s2):
            self.assertEqual(c["arms"][0], "z3_zs_ban")            # the control comes first and runs on all 13 languages
            self.assertEqual(config.arm_langs(c, "z3_zs_ban"), c["langs"])
            self.assertTrue(c["mp"]["enabled"]); self.assertFalse(c["judge_enabled"]); self.assertFalse(c["bt"]["enabled"])
            self.assertEqual(c["lid"], ["lingua", "langid"]); self.assertEqual(c["weak_langs"], WEAK)
            self.assertEqual(c["models"][0]["hf"], "Qwen/Qwen2.5-7B-Instruct")
            self.assertEqual(c["n_per_lang"], 25)
        for a in s1["arms"][1:]:
            self.assertEqual(sorted(config.arm_langs(s1, a)), sorted(WEAK))
        self.assertEqual(len(config.arm_langs(s2, "f1_zs_simfilter")), 13)
        self.assertEqual(len(driver.expected_cells(s1)), 13 + 5 * 3)
        self.assertEqual(len(driver.expected_cells(s2)), 26)

    def test_all_new_arms_are_zero_shot_with_span(self):
        for a in (config.H1, config.H2, config.C2, config.C8, config.C3, config.F1):
            self.assertIn(a, config.ZERO_SHOT_ARMS); self.assertIn(a, config.SPAN_ARMS)

    def test_yaml_and_script(self):
        y = (CONF.parent / "kaggle-run.yml").read_text()
        self.assertIn("STAGE=c1c_night bash run_kaggle.sh {session}", y)
        self.assertIn("par-parseme-ci", y)
        sh = (CONF.parent / "run_kaggle.sh").read_text()
        self.assertIn("c1c_night)", sh); self.assertIn("tee -a", sh); self.assertIn("_FAILED.zip", sh)


class Hints(unittest.TestCase):
    def test_local_texts_complete(self):
        for lang in WEAK:
            self.assertIn("{text}", hints.LOCAL[lang]); self.assertIn("{hint}", hints.LOCAL[lang])
            self.assertIn("{span}", hints.LOCAL_HINT[lang])
            p = hints.rewrite(lang, "SENT", "SPAN", "local", prompts.rewrite)
            self.assertIn("SENT", p); self.assertIn("SPAN", p); self.assertNotIn("{", p)
            self.assertNotIn("Rewrite the sentence", p)           # instruction is in the target language
        self.assertTrue(any("֐" <= ch <= "׿" for ch in hints.LOCAL["HE"]))

    def test_meaning_variant_keeps_sentence_last(self):
        for lang in WEAK:
            p = hints.rewrite(lang, "SENT", "SPAN", "meaning", prompts.rewrite)
            self.assertTrue(p.endswith("\n\nSentence: SENT"))
            self.assertIn("Idiom to remove: SPAN", p); self.assertIn("means as a whole", p)
        self.assertNotEqual(hints.rewrite("FR", "S", None, "meaning", prompts.rewrite), prompts.rewrite("FR", "S", None))

    def test_local_falls_back_to_english_for_other_languages(self):
        self.assertEqual(hints.rewrite("PL", "S", "X", "local", prompts.rewrite), prompts.rewrite("PL", "S", "X"))

    def test_conv_is_single_zero_shot_turn(self):
        it = {"raw_text": "texte", "source_sent_id": "a"}
        conv = prompts.rewrite_conv("FR", it, [{"x": 1}], "creative", span="s", variant="local")
        self.assertEqual(len(conv), 1); self.assertEqual(conv[0]["role"], "user"); self.assertIn("texte", conv[0]["content"])
        z3 = prompts.rewrite_conv("FR", it, [], "creative", span="s")
        self.assertEqual(z3[0]["content"], prompts.rewrite("FR", "texte", "s"))   # control prompt unchanged


class Threshold(unittest.TestCase):
    CFG = {"percentile": 10, "neg_percentile": 90, "floor": 0.5, "cap": 0.95}

    def test_percentile(self):
        self.assertEqual(mp.percentile([1, 2, 3, 4, 5], 50), 3)
        self.assertAlmostEqual(mp.percentile([0.0, 1.0], 25), 0.25)
        self.assertTrue(mp.percentile([], 50) != mp.percentile([], 50))

    def test_tau_uses_positive_percentile_and_negative_guard(self):
        pos = [0.80 + 0.001 * i for i in range(100)]
        t, d = mp.tau_from_sims(pos, [0.2] * 50, self.CFG)
        self.assertAlmostEqual(t, mp.percentile(pos, 10))
        t2, _ = mp.tau_from_sims(pos, [0.86 + 0.0001 * i for i in range(50)], self.CFG)   # compressed embedder range
        self.assertGreater(t2, t)
        t3, _ = mp.tau_from_sims([0.99] * 20, [0.1] * 20, self.CFG)
        self.assertEqual(t3, 0.95)                                                       # cap
        t4, _ = mp.tau_from_sims([0.1] * 20, [0.1] * 20, self.CFG)
        self.assertEqual(t4, 0.5)                                                        # floor


def cand(text, k, mp_sim, lang_ok=True, absent=True, sim=0.9):
    return {"text": text, "k": k, "mp": mp_sim, "lang_ok": lang_ok, "absent": absent, "sim": sim, "bt": None}


class SimFilter(unittest.TestCase):
    SRC = "il prend la mouche tout de suite"

    def test_greedy_kept_when_it_passes(self):
        i, info = mp.select_simfilter([cand("il se fache vite fait", 0, 0.9), cand("il s'enerve", 1, 0.99)], self.SRC, 0.8)
        self.assertEqual(i, 0); self.assertTrue(info["greedy_ok"])

    def test_resample_best_passing(self):
        cs = [cand("il se fache vite fait", 0, 0.5), cand("il s'enerve vite", 1, 0.85), cand("il s'enerve tres vite", 2, 0.92),
              cand("elle part", 3, 0.95, lang_ok=False), cand("il prend la mouche", 4, 0.97, absent=False)]
        i, info = mp.select_simfilter(cs, self.SRC, 0.8)
        self.assertEqual(i, 2); self.assertFalse(info["fallback"]); self.assertEqual(info["n_pass"], 2)

    def test_fallback_to_greedy_when_nothing_passes(self):
        i, info = mp.select_simfilter([cand("il se fache", 0, 0.3), cand("autre chose", 1, 0.4)], self.SRC, 0.8)
        self.assertEqual(i, 0); self.assertTrue(info["fallback"])

    def test_copy_and_degenerate_rejected(self):
        self.assertFalse(mp.cand_ok(cand(self.SRC, 0, 0.99), self.SRC, 0.8))
        self.assertFalse(mp.cand_ok(cand("la la la la la la la la la la", 0, 0.99), self.SRC, 0.8))


class Selection(unittest.TestCase):
    def test_c2_uses_only_first_four_samples(self):
        from parpar.c1 import gen
        cfg = config.load(CONF / "c1c_s1.json")
        src = "il prend la mouche"
        cands = [cand("g", 0, 0.9, sim=0.75)] + [cand(f"s{k}", k, 0.9, sim=0.72 + 0.01 * k) for k in range(1, 9)]
        cands[8]["sim"] = 0.99                                    # best candidate is sample 8
        pools = [{"sid": "x", "cands": cands}]
        items = [{"raw_text": src, "source_sent_id": "x"}]
        p8, _ = gen.select_c(cfg, "FR", items, pools, config.C8, 0.8)
        p4, per = gen.select_c(cfg, "FR", items, pools, config.C2, 0.8)
        self.assertEqual(p8, ["s8"])
        self.assertNotEqual(p4, ["s8"]); self.assertLessEqual(int(p4[0][1:]) if p4[0] != "g" else 0, 4)
        p3, per3 = gen.select_c(cfg, "FR", items, pools, config.C3, 0.8)
        self.assertEqual(p3, ["g"]); self.assertEqual(per3[0]["chosen_k"], 0)


class LangIDTolerance(unittest.TestCase):
    def test_script_backend_and_log(self):
        l = langid.LangID("script")
        self.assertEqual(l.backend, "script")
        self.assertFalse(l.wrong("שלום עולם", "HE")); self.assertTrue(l.wrong("Il part demain", "HE"))

    def test_lingua_request_never_crashes_and_reports_backend(self):
        l = langid.LangID("lingua")      # lingua/langid are not installed on the Mac: must degrade, not raise
        self.assertIn(l.backend, ("lingua", "langid", "script"))
        self.assertFalse(l.wrong("Il part demain matin pour Paris avec ses amis", "FR") and l.backend == "script")

    def test_fake_statistical_backend_with_tolerance(self):
        class R:  # mimics lingua's Language enum member
            def __init__(s, n): s.name = n

        class D:
            def detect_language_of(s, t): return R("ENGLISH") if "the" in t else (None if "???" in t else R("FRENCH"))

        old = langid.LangID._load_lingua
        langid.LangID._load_lingua = staticmethod(lambda: ("lingua", D()))
        try:
            l = langid.LangID("lingua")
            self.assertEqual(l.backend, "lingua")
            self.assertFalse(l.wrong("il part demain matin pour paris", "FR"))
            self.assertTrue(l.wrong("he leaves in the morning for paris", "FR"))
            self.assertFalse(l.wrong("il part", "FR"))                       # too short: script check (Latin = ok)
            self.assertFalse(l.wrong("??? ??? lettres lettres lettres", "FR"))   # detector returns None: script check
        finally:
            langid.LangID._load_lingua = staticmethod(old)

    def test_chain_falls_through_to_langid(self):
        old = langid.LangID._load_lingua
        def boom(): raise ImportError("no lingua")
        langid.LangID._load_lingua = staticmethod(boom)
        try:
            l = langid.LangID("lingua")
            self.assertIn(l.backend, ("langid", "script"))
        finally:
            langid.LangID._load_lingua = staticmethod(old)


def _persent(root, seed, arm, lang, bert, mp_sims=None):
    d = Path(root) / f"seed{seed}" / "qwen2.5-7b" / arm / lang
    d.mkdir(parents=True, exist_ok=True)
    sids = [f"{lang}{seed}_{i}" for i in range(len(bert))]
    (d / "persent.json").write_text(json.dumps({"gate": [b > 0 for b in bert], "sim": [0.9] * len(bert), "mp": mp_sims,
                                                "bert": bert, "sids": sids}))
    (d / "score_row.json").write_text(json.dumps({"gate_pass": 0.7, "copy_rate": 0.0, "garbage_rate": 0.0,
                                                  "mp_sim_to_src": 0.9, "mp_below_tau": 0.1, "entropy": 4.0}))


def _fill(root, cfg, seeds, delta, skip=()):
    """z3 = 50 everywhere; every other arm = 50 + delta on its languages."""
    for seed in seeds:
        for arm, lang in driver.expected_cells(cfg):
            if (seed, arm, lang) in skip:
                continue
            base = 50.0 + (seed % 5) * 2 + (3 if lang == "HE" else 0)
            d = 0.0 if arm == "z3_zs_ban" else delta.get(arm, 0.0)
            _persent(root, seed, arm, lang, [base + d + (i % 3) for i in range(10)], [0.9] * 10)


class Driver(unittest.TestCase):
    def test_completeness_flags_incomplete_and_not_started(self):
        cfg = config.load(CONF / "c1c_s1.json")
        with tempfile.TemporaryDirectory() as t:
            _fill(t, cfg, [42, 123], {}, skip={(123, "h1_hint_local", "RO")})
            c = driver.completeness(t, cfg, [42, 123, 2024])
            self.assertEqual(c[42]["status"], "complete")
            self.assertEqual(c[123]["status"], "incomplete"); self.assertEqual(c[123]["missing"], ["h1_hint_local/RO"])
            self.assertEqual(c[2024]["status"], "not_started")

    def test_completeness_gen_stage_needs_only_generation_files(self):
        # the retry loop must not re-run a seed just because scoring (persent.json) has not happened yet
        cfg = config.load(CONF / "c1c_s1.json")
        with tempfile.TemporaryDirectory() as t:
            for arm, lang in driver.expected_cells(cfg):
                d = Path(t) / "seed42" / driver.model_dir(cfg) / arm / lang
                d.mkdir(parents=True)
                (d / "test.system.json").write_text("[]"); (d / "meta.json").write_text("{}")
            self.assertEqual(driver.completeness(t, cfg, [42], stage="gen")[42]["status"], "complete")
            self.assertEqual(driver.completeness(t, cfg, [42])[42]["status"], "not_started")  # strict (scored) check unchanged

    def test_override_and_smoke_check(self):
        cfg = config.load(CONF / "c1c_s1.json", {"langs": ["FR", "HE"]})
        self.assertEqual(driver.override(cfg, 123, {"gen_batch": 4}), {"seed": 123, "shard_by": "lang", "gen_batch": 4})
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(driver.smoke_check(cfg, t), ["metrics.csv missing"])
            with open(Path(t) / "metrics.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model", "arm", "lang", "gated_bertscore", "mp_sim_to_src"])
                for arm, lang in driver.expected_cells(cfg):
                    w.writerow(["m", arm, lang, "50", "0.9"])
                w.writerow(["m", "z3_zs_ban", "MACRO", "50", "0.9"])
            self.assertEqual(driver.smoke_check(cfg, t), [])
            with open(Path(t) / "metrics.csv", newline="") as fh:
                rows = list(csv.reader(fh))
            with open(Path(t) / "metrics.csv", "w", newline="") as f:
                csv.writer(f).writerows(rows[:-3])
            self.assertTrue(any("no scored row" in p for p in driver.smoke_check(cfg, t)))


class Summary(unittest.TestCase):
    def test_winner_survives_only_if_macro_and_weak_ci_exclude_zero(self):
        cfg = config.load(CONF / "c1c_s1.json")
        with tempfile.TemporaryDirectory() as t:
            _fill(t, cfg, [42, 123, 2024], {"h1_hint_local": 30.0, "h2_meaning_guide": 0.0})
            s = summary.summarize(t, cfg, [42, 123, 2024], reps=100)
            self.assertEqual(s["seeds_complete"], [42, 123, 2024]); self.assertEqual(s["incomplete_seeds"], {})
            h1 = s["arms"]["h1_hint_local"]["vs_control"]
            self.assertAlmostEqual(h1["weak_mean"]["diff"], 30.0, places=3)
            self.assertAlmostEqual(h1["macro13"]["diff"], 30.0 * 3 / 13, places=3)   # arm inherits the control elsewhere
            self.assertTrue(h1["survives"])
            self.assertFalse(s["arms"]["h2_meaning_guide"]["vs_control"]["survives"])
            self.assertEqual(s["decision"]["status"], "continue"); self.assertEqual(s["decision"]["best"], "h1_hint_local")
            self.assertIn("HE", s["per_language"]); self.assertIn("h1_hint_local", s["per_language"]["HE"])
            self.assertNotIn("h1_hint_local", s["per_language"]["PL"])
            md = summary.to_markdown(s)
            self.assertIn("Kill criterion: continue", md); self.assertNotIn("INCOMPLETE", md)

    def test_kill_when_nothing_beats_control(self):
        cfg = config.load(CONF / "c1c_s1.json")
        with tempfile.TemporaryDirectory() as t:
            _fill(t, cfg, [42, 123, 2024], {})
            s = summary.summarize(t, cfg, [42, 123, 2024], reps=50)
            self.assertEqual(s["decision"]["status"], "kill")
            self.assertIn("park prompt work", s["decision"]["why"])

    def test_incomplete_seed_listed_and_excluded(self):
        cfg = config.load(CONF / "c1c_s1.json")
        with tempfile.TemporaryDirectory() as t:
            _fill(t, cfg, [42, 123, 2024], {"h1_hint_local": 30.0}, skip={(2024, "c1_n8_rerank", "HE")})
            s = summary.summarize(t, cfg, [42, 123, 2024], reps=50)
            self.assertEqual(s["seeds_complete"], [42, 123]); self.assertIn("2024", s["incomplete_seeds"])
            self.assertIn("INCOMPLETE", summary.to_markdown(s))
            self.assertIn("warning", s["decision"])

    def test_single_complete_seed_is_undetermined(self):
        cfg = config.load(CONF / "c1c_s1.json")
        with tempfile.TemporaryDirectory() as t:
            _fill(t, cfg, [42], {"h1_hint_local": 30.0})
            self.assertEqual(summary.summarize(t, cfg, [42], reps=50)["decision"]["status"], "undetermined")

    def test_seed_ci(self):
        m, lo, hi, n = summary.seed_ci([1.0, 1.0, 1.0])
        self.assertEqual((m, lo, hi, n), (1.0, 1.0, 1.0, 3))
        m, lo, hi, n = summary.seed_ci([0.0, 2.0, 4.0])      # sd 2, t(2) = 4.303 -> half-width 4.97
        self.assertAlmostEqual(hi - m, 4.303 * 2 / 3 ** 0.5, places=2); self.assertLess(lo, 0)
        self.assertTrue(summary.seed_ci([1.0])[1] != summary.seed_ci([1.0])[1])


class GenerateStub(unittest.TestCase):
    """generate_phase with a fake model/embedders on synthetic sentences: arms, language restriction, pool sharing, filter."""

    def setUp(self):
        import numpy as np
        from parpar import data
        from parpar.c1 import gen
        self.gen, self.data = gen, data
        calls = self.calls = []

        class Tok:
            def encode(self, s, add_special_tokens=False):
                s = s.strip()
                return [hash(s[i:i + 3]) % 1000 + 1 for i in range(0, len(s), 3)] if s else []

            def decode(self, ids): return "xxx"

        class FakeChat:
            def __init__(s, spec): s.tok, s.load_s = Tok(), 0.0
            def probe(s): return True, "ok"
            def unload(s): pass

            def generate(s, convs, max_new_tokens=96, sample=False, n=1, bans=None, **kw):
                calls.append((len(convs), sample, n, bool(bans), convs[0][-1]["content"][:40]))
                return [[f"paraphrase {i} {j} nouveau" for j in range(n if sample else 1)] for i in range(len(convs))]

        class FakeEmb:
            def __init__(s, hf, **kw): pass
            def encode(s, texts): return np.array([[1.0, 0.0]] * len(list(texts)))

        class FakeLid:
            def __init__(s, b): s.requested, s.backend = b, "script"
            def wrong(s, t, lang): return False

        self.saved = (gen.Chat, gen.Embedder, gen.LangID, gen.common.gating, gen.common.sample_items,
                      data.validate_predictions, mp.load_embedder, mp.get_thresholds)
        gen.Chat, gen.Embedder, gen.LangID = FakeChat, FakeEmb, FakeLid
        gen.common.gating = lambda models: {m["name"]: {"gated": None} for m in models}
        mk = lambda lang, i: {"source_sent_id": f"{lang}{i}", "text": f" il [[prend]] [[mouche{i}]] ",
                              "raw_text": f"il prend mouche{i}", "label": ["Creative: il se fache", "Minimal: il s'enerve"]}
        gen.common.sample_items = lambda cfg, lang: ([mk(lang, i) for i in range(3)], [mk(lang, i) for i in range(12)])
        data.validate_predictions = lambda pred, blind=None: []
        mp.load_embedder = lambda cfg: (FakeEmb("x"), "fake")
        self.tau = 0.5
        mp.get_thresholds = lambda cfg, emb, name: {l: {"tau": self.tau} for l in config.LANGS13}

    def tearDown(self):
        g = self.gen
        g.Chat, g.Embedder, g.LangID, g.common.gating, g.common.sample_items = self.saved[:5]
        self.data.validate_predictions = self.saved[5]
        mp.load_embedder, mp.get_thresholds = self.saved[6:]

    def cfg(self, name, **over):
        base = {"langs": ["FR", "PL", "HE"], "idiom_source": "gold", "shard_by": "lang", "weak_langs": ["FR", "HE"]}
        return config.load(CONF / name, {**base, **over})

    def test_session1_arms_restricted_to_weak_languages(self):
        cfg = self.cfg("c1c_s1.json", n_candidates=8)
        with tempfile.TemporaryDirectory() as t:
            self.gen.generate_phase(cfg, t, shard=(0, 1))
            m = Path(t) / "qwen2.5-7b"
            for lang in ("FR", "PL", "HE"):
                self.assertTrue(common.done(m / "z3_zs_ban" / lang), lang)
            for arm in cfg["arms"][1:]:
                self.assertTrue(common.done(m / arm / "FR"), arm); self.assertTrue(common.done(m / arm / "HE"), arm)
                self.assertFalse((m / arm / "PL").exists(), arm)
            pool = json.loads((m / "c1_n8_rerank" / "FR" / "pool.json").read_text())
            self.assertEqual(sorted(c["k"] for c in pool[0]["cands"])[0], 0)
            self.assertGreaterEqual(len(pool[0]["cands"]), 2)
            self.assertTrue(all(c["mp"] is not None for c in pool[0]["cands"]))
            # one shared pool: a single 8-sample call per language for c2 / c1_n8 / c3
            self.assertEqual(sum(1 for c in self.calls if c[1] and c[2] == 8), 2)
            h1 = json.loads((m / "h1_hint_local" / "FR" / "meta.json").read_text())
            self.assertEqual(h1["variant"], "local"); self.assertTrue(h1["local_text"])
            self.assertTrue(any(c[4].startswith("La phrase suivante") for c in self.calls))
            self.assertTrue(any("Idiom to remove" in c[4] or c[4].startswith("The following French") for c in self.calls))

    def test_filter_arm_resamples_only_rejected_sentences(self):
        import numpy as np
        cfg = self.cfg("c1c_s2.json", langs=["FR"])
        # sentence 0: greedy fails the filter (mp 0.2); the others pass (1.0)
        class E:
            def encode(s, texts):
                texts = list(texts)
                return np.array([[0.2, 0.0] if "paraphrase 0 0" in x else [1.0, 0.0] for x in texts])
        mp.load_embedder = lambda cfg: (E(), "fake")
        self.tau = 0.5
        mp.get_thresholds = lambda cfg, emb, name: {"FR": {"tau": 0.6}}
        with tempfile.TemporaryDirectory() as t:
            self.gen.generate_phase(cfg, t, shard=(0, 1))
            m = Path(t) / "qwen2.5-7b" / "f1_zs_simfilter" / "FR"
            meta = json.loads((m / "meta.json").read_text())
            self.assertEqual([p["resampled"] for p in meta["per_sentence"]], [True, False, False])
            sampled = [c for c in self.calls if c[1]]
            self.assertEqual([c[0] for c in sampled], [1])        # resampling ran for one sentence only
            self.assertEqual(meta["tau"], 0.6)


if __name__ == "__main__":
    unittest.main()
