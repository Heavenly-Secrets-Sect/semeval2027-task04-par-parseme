"""C2 unit tests (pure python, seconds, no downloads): harness deadline + partial zip, folds, spans, lexicon, job plan,
span sources of the new arms, assembly, summary statistics and decision rules, run script and manifest."""
import json
import os
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parpar import data  # noqa: E402
from parpar.c1 import config, gen, llm  # noqa: E402
from parpar.c1.config import LANGS13  # noqa: E402
from parpar.c2 import assemble, folds, harness, plan, spans, summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "configs"
HAVE_DATA = (data.DATA / "FR" / "train.json").exists()
SESSIONS = [1, 2, 3, 4, 5, 6, 7, 8]


class Harness(unittest.TestCase):
    def test_hard_stop(self):
        self.assertEqual(harness.hard_stop(1000, 9), 1000 + 7.75 * 3600)
        t0, b, hs = harness.session_bounds({"SESSION_T0": "100", "BUDGET_HOURS": "9"})
        self.assertEqual((t0, b, hs), (100.0, 9.0, 100 + 7.75 * 3600))
        self.assertEqual(harness.session_bounds({"SESSION_T0": "100", "HARD_STOP": "500"})[2], 500.0)

    def test_can_start_uses_safety_factor(self):
        self.assertTrue(harness.can_start(0, 100, 130))
        self.assertFalse(harness.can_start(0, 100, 129.9))

    def test_priors_measured_replace_default_and_failures_count(self):
        p = harness.Priors({"tag": 480})
        self.assertEqual(p.est("tag"), 480)
        self.assertEqual(p.est("unknown", 77), 77)
        p.add("tag", 100); p.add("tag", 300)  # e.g. one failed after 100 s, one ok after 300 s
        self.assertEqual(p.est("tag"), 200)

    def test_partial_zip_atomic_and_small(self):
        with tempfile.TemporaryDirectory() as t:
            w, out = Path(t) / "work", Path(t) / "out"
            (w / "c2" / "draws").mkdir(parents=True)
            (w / "c2" / "draws" / "a.json").write_text("{}")
            (w / "session.log").write_text("log")
            (w / "par-parseme").mkdir(); (w / "par-parseme" / "train.json").write_text("data")
            (w / "x.safetensors").write_text("weights")
            (w / "c2" / "adapter").mkdir(); (w / "c2" / "adapter" / "w.json").write_text("{}")
            z = out / "c2_s1_partial.zip"
            harness.zip_dir_atomic(w, z)
            names = set(zipfile.ZipFile(z).namelist())
            self.assertEqual(names, {"c2/draws/a.json", "session.log"})
            self.assertEqual([p.name for p in out.iterdir()], ["c2_s1_partial.zip"])  # no temp file left behind
            (w / "more.json").write_text("{}")
            harness.zip_dir_atomic(w, z)  # rewrite in place
            self.assertIn("more.json", zipfile.ZipFile(z).namelist())

    def test_zip_never_named_zip_while_writing(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "s"; src.mkdir(); (src / "a").write_text("x")
            seen = []
            orig = os.replace
            try:
                os.replace = lambda a, b: (seen.append(Path(a).name), orig(a, b))[1]
                harness.zip_dir_atomic(src, Path(t) / "o" / "f.zip")
            finally:
                os.replace = orig
            self.assertTrue(seen and not seen[0].endswith(".zip"))


class Folds(unittest.TestCase):
    def _items(self):
        its = []
        for i in range(40):
            idi = f"idiom{i % 13}"
            its.append({"source_sent_id": f"s{i}", "text": f"a [[{idi} x]] b", "raw_text": f"a {idi} x b"})
        return its

    def test_groups_never_cross_folds_and_balanced(self):
        its = self._items()
        f = folds.assign(its, 5, 0, "FR")
        by = {}
        for it in its:
            by.setdefault(folds.group_key(it), set()).add(f[it["source_sent_id"]])
        self.assertTrue(all(len(v) == 1 for v in by.values()))
        sizes = [list(f.values()).count(k) for k in range(5)]
        self.assertLessEqual(max(sizes) - min(sizes), 4)
        self.assertEqual(f, folds.assign(its, 5, 0, "FR"))  # deterministic

    @unittest.skipUnless(HAVE_DATA, "task data not on disk")
    def test_real_data_every_sentence_one_fold(self):
        items = folds.all_items()
        fm = folds.fold_map(items)
        self.assertEqual(sum(len(v) for v in fm.values()), 1601)
        for lang, its in items.items():
            g = {}
            for it in its:
                g.setdefault(folds.group_key(it), set()).add(fm[lang][it["source_sent_id"]])
            self.assertTrue(all(len(v) == 1 for v in g.values()), lang)


class Spans(unittest.TestCase):
    def test_gold_mask_contraction(self):
        text = " Sem aéreo , inclui [[café de a manhã]] ."
        raw = "Sem aéreo, inclui café da manhã."
        m = spans.gold_char_mask(text, raw)
        self.assertEqual("".join(c for c, b in zip(raw, m) if b), "cafédamanhã")
        units = spans.word_units(raw)
        self.assertEqual([raw[s:e] for s, e in (units[i] for i in spans.units_from_mask(units, m))],
                         ["café", "da", "manhã."])

    def test_gold_mask_discontinuous_and_ja(self):
        m = spans.gold_char_mask(" що вже [[пройшли]] цей [[шлях]] .", "що вже пройшли цей шлях.")
        self.assertEqual(spans.gold_entry({"text": " що вже [[пройшли]] цей [[шлях]] .", "raw_text": "що вже пройшли цей шлях."}, "UK"),
                         ("пройшли", "шлях"))
        self.assertFalse(m[0])
        ja = {"text": " 当初 から バウ を [[気 に 入っ]] ている 。", "raw_text": "当初からバウを気に入っている。"}
        self.assertEqual(spans.gold_entry(ja, "JA"), ("気に入っ",))

    def test_select_never_empty_and_span_text(self):
        self.assertEqual(spans.select([0.1, 0.3, 0.2]), [1])
        self.assertEqual(spans.select([0.9, 0.1, 0.8]), [0, 2])
        raw = "il a cassé sa pipe hier"
        u = spans.word_units(raw)
        self.assertEqual(spans.span_text(raw, u, [2, 4], "FR"), "cassé ... pipe")
        self.assertEqual(spans.span_text(raw, u, [2, 3, 4], "FR"), "cassé sa pipe")

    def test_sentence_eval_and_aggregate(self):
        raw = "il a cassé sa pipe hier"
        mask = spans.gold_char_mask(" il a [[cassé sa pipe]] hier", raw)
        u = spans.word_units(raw)
        r = spans.sentence_eval(raw, mask, spans.chars_of(u, [2, 4]), "FR")
        self.assertTrue(r["hit"]); self.assertFalse(r["exact"]); self.assertAlmostEqual(r["p"], 1.0)
        self.assertAlmostEqual(r["r"], 2 / 3)
        r2 = spans.sentence_eval(raw, mask, spans.chars_of(u, [5]), "FR")
        self.assertFalse(r2["hit"])
        a = spans.aggregate([r, r2])
        self.assertEqual(a["hit"], 0.5)
        self.assertAlmostEqual(a["micro_p"], 2 / 3)

    def test_unit_probs_and_forms(self):
        raw = "il a cassé sa pipe"
        u = spans.word_units(raw)
        offs = [(0, 0), (0, 2), (3, 4), (5, 8), (8, 10), (11, 13), (14, 18), (0, 0)]
        probs = [0, .1, .1, .9, .4, .7, .95, 0]
        up = spans.unit_probs(u, offs, probs)
        self.assertEqual(up, [.1, .1, .9, .7, .95])
        ch = spans.select(up)
        self.assertEqual(spans.forms_of(raw, u, ch, "FR", config.DEFAULTS["ban"]), ["cassé", "pipe"])  # "sa" < 3 letters

    def test_lexicon_needs_two_words_and_prefers_longest(self):
        tr = [{"text": " il a [[cassé sa pipe]] .", "raw_text": "il a cassé sa pipe."},
              {"text": " [[pipe]] .", "raw_text": "pipe."},
              {"text": " [[sa pipe]] .", "raw_text": "sa pipe."}]
        lex = spans.build_lexicon(tr, "FR")
        self.assertNotIn(("pipe",), lex)
        raw = "Il a enfin cassé sa pipe hier."
        m = spans.lexicon_match(raw, lex, "FR")
        u = spans.word_units(raw)
        self.assertEqual([raw[s:e] for s, e in (u[i] for i in m)], ["cassé", "sa", "pipe"])
        self.assertIsNone(spans.lexicon_match("rien à voir", lex, "FR"))

    def test_chars_from_forms(self):
        raw = "Il a cassé sa pipe."
        ch = spans.chars_from_forms(raw, ["pipe"], "FR")
        self.assertEqual("".join(raw[j] for j in sorted(ch)), "pipe.")


class Plan(unittest.TestCase):
    def test_all_sessions_valid_and_short(self):
        for k in SESSIONS:
            s = plan.load(CONF / f"c2_s{k}.json")
            self.assertEqual(plan.validate(s), [], k)
            self.assertLessEqual(plan.est_hours(s), 7.0, k)  # brief: <= ~7 h of planned work per session
            self.assertEqual(s["n_folds"], 5)
            for t in s.get("taggers", {}).values():
                self.assertTrue(set(t["seeds"]) <= set(s["draws"]))

    def test_s1_order_gates_first_and_dependencies(self):
        s = plan.load(CONF / "c2_s1.json")
        jobs = plan.build(s)
        ids = [j.id for j in jobs]
        self.assertEqual(ids[0], "gate_scorer"); self.assertTrue(ids[1].startswith("gate_") and ids[2].startswith("gate_"))
        self.assertIn("rescore_org", ids)
        dec = next(j for j in jobs if j.id == "dec_qwen7b_d42_sh0")
        self.assertEqual(dec.requires, ["gate_qwen7b"])
        self.assertEqual(sorted(dec.after), sorted(f"tag_xlmr_s42_f{f}" for f in range(5)))
        sc = next(j for j in jobs if j.id == "score_d42")
        self.assertIn("dec_qwen7b_d42_sh1", sc.after)
        self.assertLess(ids.index("score_d42"), ids.index("tag_xlmr_s123_f0"))  # draw-major: draw 42 finishes first
        self.assertEqual(len([j for j in jobs if j.kind == "tag:xlmr"]), 15)
        self.assertEqual(s["families"]["qwen7b"]["arms"], ["z3_zs_ban", "ban_tagger", "oracle_lex_tagger", "ban_gold"])
        self.assertEqual(len(plan.build(s, smoke_only=True)), 4)

    def test_sft_sessions_pair_seed_with_draw(self):
        for k, seed in ((2, 42), (3, 123), (4, 2024), (5, 42), (6, 123), (7, 2024)):
            s = plan.load(CONF / f"c2_s{k}.json")
            self.assertEqual(s["draws"], [seed]); self.assertEqual(s["sft"]["seeds"], [seed])
            jobs = {j.id: j for j in plan.build(s)}
            j = jobs[f"sft_s{seed}_f0"]
            self.assertEqual(j.requires, ["gate_sft"])
            self.assertEqual(jobs["gate_sft"].requires, ["gate_scorer"])
            self.assertEqual(len(j.after), 5)
            self.assertIn(f"sft_s{seed}_f4", jobs[f"score_d{seed}"].after)
            self.assertEqual(s["sft"]["candidates"][0]["quant"], "4bit")

    def test_gated_families_have_fallbacks_and_gptoss_is_optional(self):
        s3, s4, s8 = (plan.load(CONF / f"c2_s{k}.json") for k in (9, 10, 11))
        self.assertEqual([c["hf"] for c in s3["families"]["llama8b"]["candidates"]],
                         ["meta-llama/Llama-3.1-8B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"])
        self.assertEqual(s4["families"]["aya8b"]["candidates"][1]["hf"], "Qwen/Qwen2.5-7B-Instruct")
        g = s8["families"]["gptoss20b"]
        self.assertTrue(g["optional"]); self.assertEqual(g["gpus"], 2)
        self.assertEqual(s8["stop_session_if_failed"], ["gate_gptoss20b"])

    def test_same_samples_and_folds_everywhere(self):
        for k in SESSIONS:
            s = plan.load(CONF / f"c2_s{k}.json")
            self.assertEqual((s["n_per_lang"], s["n_folds"], s["fold_seed"]), (25, 5, 0))
            self.assertTrue(set(s["draws"]) <= {42, 123, 2024})


class FakeTok:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text[:3]]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class FakeChat:
    def __init__(self):
        self.tok, self.calls = FakeTok(), []

    def generate(self, convs, max_new_tokens=96, bans=None, bs=8, **kw):
        self.calls.append((convs, bans))
        return [["Réécrit."] for _ in convs]


class NewArms(unittest.TestCase):
    def _item(self):
        return {"source_sent_id": "s1", "text": " Il a [[cassé sa pipe]] hier .", "raw_text": "Il a cassé sa pipe hier.",
                "label": ["Minimal: Il est mort hier.", "Creative: Il nous a quittés hier."]}

    def test_constants(self):
        for a in config.C2_SIMPLE_ARMS:
            self.assertIn(a, config.ZERO_SHOT_ARMS)
            self.assertNotIn(a, config.SPAN_ARMS)  # no LLM extraction pass is triggered by the C2 arms

    def test_span_sources_and_prompts(self):
        it = self._item()
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "spans.json"
            f.write_text(json.dumps({"FR|s1": {"span": "sa pipe", "forms": ["pipe"]}}))
            cfg = config.merge(config.DEFAULTS, {"span_files": {config.BAN_TAGGER: str(f), config.SFT_BAN: str(f)},
                                                 "models": [{"name": "x", "hf": "x"}]})
            self.assertEqual(gen.span_for(cfg, "FR", it, {}, config.BAN_TAGGER), ("sa pipe", ["pipe"]))
            self.assertEqual(gen.span_for(cfg, "FR", it, {}, config.BAN_GOLD)[1], ["cassé", "pipe"])
            other = dict(it, source_sent_id="zz")
            self.assertEqual(gen.span_for(cfg, "FR", other, {}, config.BAN_TAGGER), ("", []))
            ch = FakeChat()
            preds, per = gen.run_simple(ch, cfg, config.BAN_TAGGER, "FR", [it], [], {})
            self.assertIn("Idiom to remove: sa pipe", ch.calls[-1][0][0][-1]["content"])
            self.assertTrue(ch.calls[-1][1][0]["single"] or ch.calls[-1][1][0]["pair"])
            self.assertEqual(per[0]["forms"], ["pipe"]); self.assertFalse(per[0]["span_missing"])
            gen.run_simple(ch, cfg, config.SFT_BAN, "FR", [it], [], {})
            self.assertNotIn("Idiom to remove", ch.calls[-1][0][0][-1]["content"])  # SFT prompt as trained
            self.assertTrue(ch.calls[-1][1][0]["pair"])
            gen.run_simple(ch, cfg, config.SFT_ZS, "FR", [it], [], {})
            self.assertIsNone(ch.calls[-1][1])
            self.assertEqual(len(ch.calls[-1][0][0]), 1)  # zero-shot: no example turns

    def test_final_channel(self):
        t = "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>Bonjour.<|return|>"
        self.assertEqual(llm.final_channel(t), "Bonjour.")
        self.assertEqual(llm.final_channel("<|channel|>analysis<|message|>cut by length"), "")


@unittest.skipUnless(HAVE_DATA, "task data not on disk")
class Assemble(unittest.TestCase):
    def test_tagger_oracle_folds_give_perfect_spans_and_lexicon(self):
        scfg = {"draws": [42], "n_per_lang": 25, "n_folds": 5, "fold_seed": 0}
        items = folds.all_items()
        fm = folds.fold_map(items)
        with tempfile.TemporaryDirectory() as t:
            d = assemble.tagger_dir(t, "xlmr", 42)
            d.mkdir(parents=True)
            preds = {f: {} for f in range(5)}
            for lang, its in items.items():
                for it in its:
                    raw = it["raw_text"]
                    m = spans.gold_char_mask(it["text"], raw)
                    u = spans.word_units(raw) if lang != "JA" else [(j, j + 1) for j in range(len(raw)) if not raw[j].isspace()]
                    ch = spans.units_from_mask(u, m)
                    preds[fm[lang][it["source_sent_id"]]][folds.key(lang, it["source_sent_id"])] = {
                        "lang": lang, "sid": it["source_sent_id"], "units": u, "chosen": ch,
                        "span": spans.span_text(raw, u, ch, lang), "forms": spans.forms_of(raw, u, ch, lang, assemble.BAN)}
            for f in range(4):
                (d / f"fold{f}.json").write_text(json.dumps({"meta": {"fold": f}, "pred": preds[f]}))
            self.assertFalse(assemble.tagger(t, scfg, "xlmr", 42, items))  # one fold missing: not ready
            (d / "fold4.json").write_text(json.dumps({"meta": {"fold": 4, "collapsed": True}, "pred": preds[4]}))
            self.assertTrue(assemble.tagger(t, scfg, "xlmr", 42, items))
            ev = json.loads((d / "span_eval.json").read_text())
            self.assertAlmostEqual(ev["sources"]["tagger"]["all"]["MACRO"]["hit"], 1.0)
            self.assertAlmostEqual(ev["sources"]["tagger"]["all"]["MACRO"]["micro_f1"], 1.0)
            self.assertEqual(ev["collapsed_folds"], [4])
            sp = json.loads((d / "spans.json").read_text())
            self.assertEqual(len(sp), 1601)
            lex = json.loads((d / "spans_lex.json").read_text())
            self.assertEqual(len(lex), 1601)
            self.assertTrue(any(v["source"] == "lex" for v in lex.values()))
            self.assertTrue(0 < ev["lexicon_coverage"]["FA"] < 1)  # FA: 104 sentences, 48 distinct idioms

    def test_sft_folds_assemble_in_draw_order(self):
        scfg = {"draws": [42], "n_per_lang": 25, "n_folds": 5, "fold_seed": 0}
        items = folds.all_items()
        fm = folds.fold_map(items)
        cfg = {"split": "train", "n_per_lang": 25, "seed": 42}
        from parpar.c1 import common
        with tempfile.TemporaryDirectory() as t:
            dd = Path(t) / "draws" / "seed42"
            for lang in LANGS13:
                its, _ = common.sample_items(cfg, lang)
                for f in range(5):
                    sub = [it for it in its if fm[lang][it["source_sent_id"]] == f]
                    p = assemble.sft_fold_path(dd, "m", "sft_zs", lang, f)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps({"sids": [it["source_sent_id"] for it in sub],
                                             "preds": [f"P {it['source_sent_id']}" for it in sub],
                                             "per": [{"sid": it["source_sent_id"]} for it in sub], "elapsed_s": 1.0,
                                             "train": {"training_ok": True}}))
            self.assertEqual(assemble.sft(dd, scfg, "m", ["sft_zs"], 42), 13)
            its, _ = common.sample_items(cfg, "HE")
            got = json.loads((dd / "m" / "sft_zs" / "HE" / "test.system.json").read_text())
            self.assertEqual([g["source_sent_id"] for g in got], [it["source_sent_id"] for it in its])
            self.assertEqual(assemble.sft(dd, scfg, "m", ["sft_zs"], 42), 0)  # idempotent


def _cell(root, seed, model, arm, lang, vals, row=None):
    d = Path(root) / f"seed{seed}" / model / arm / lang
    d.mkdir(parents=True, exist_ok=True)
    (d / "persent.json").write_text(json.dumps({"bert": vals, "gate": [v > 0 for v in vals],
                                                "sids": [f"{lang}{seed}_{i}" for i in range(len(vals))]}))
    base = {"gate_pass": 0.7, "copy_rate": 0.0, "garbage_rate": 0.0, "wrong_lang_lingua": 0.01,
            "idiom_present_gold": 0.2, "mp_below_tau": 0.2, "entropy": 5.0, "variety": 100, "balance": 0.9}
    (d / "score_row.json").write_text(json.dumps({**base, **(row or {})}))


class Summary(unittest.TestCase):
    def test_bootstrap_primary_and_decisions(self):
        with tempfile.TemporaryDirectory() as t:
            for s in (42, 123, 2024):
                for l in LANGS13:
                    v = [50 + (i % 7) for i in range(25)]
                    _cell(t, s, "qwen2.5-7b", "z3_zs_ban", l, v)
                    _cell(t, s, "qwen2.5-7b", "ban_gold", l, [x + 12 for x in v])
                    _cell(t, s, "qwen2.5-7b", "ban_tagger", l, [x + 4 + (i % 2) for i, x in enumerate(v)])
                    if not (s == 2024 and l == "HE"):  # one missing cell: that draw is dropped for this system
                        _cell(t, s, "qwen2.5-7b-sft", "sft_zs", l, [x - 1 for x in v], {"copy_rate": 0.0})
            r = summary.summarize([("this", t)], reps=300)
            self.assertEqual(r["control"], "this:qwen2.5-7b:z3_zs_ban")
            c = r["comparisons"]["this:qwen2.5-7b:ban_gold vs this:qwen2.5-7b:z3_zs_ban"]
            self.assertAlmostEqual(c["boot"], 12.0); self.assertTrue(c["beats_boot"])
            self.assertEqual(r["systems"]["this:qwen2.5-7b-sft:sft_zs"]["seeds"], [42, 123])
            self.assertEqual(r["systems"]["this:qwen2.5-7b-sft:sft_zs"]["incomplete_seeds"], [2024])
            d = r["decisions"]
            self.assertIn("PROPOSE", d["b_oracle"]["verdict"])
            self.assertIn("does not survive", d["a_encoder"]["verdict"])  # no tagger span eval -> hit unknown
            self.assertEqual(d["c_sft"]["this:qwen2.5-7b-sft:sft_zs"]["verdict"], "SFT negative row")
            md = summary.to_markdown(r)
            self.assertIn("PRIMARY CI = paired sentence-cluster bootstrap", md)

    def test_oracle_small_gain_triggers_fallback(self):
        with tempfile.TemporaryDirectory() as t:
            for s in (42, 123):
                for l in LANGS13:
                    v = [50 + (i % 5) for i in range(10)]
                    _cell(t, s, "qwen2.5-7b", "z3_zs_ban", l, v)
                    _cell(t, s, "qwen2.5-7b", "ban_gold", l, [x + 2 for x in v])
            r = summary.summarize([("this", t)], reps=200)
            self.assertIn("FALLBACK", r["decisions"]["b_oracle"]["verdict"])


class ScriptAndManifest(unittest.TestCase):
    def test_run_script_harness(self):
        sh = (ROOT / "run_kaggle.sh").read_text()
        self.assertLess(sh.index("SESSION_T0="), sh.index('SESSION="${1:?session}"'))  # clock taken first
        self.assertIn("(b - 1.25) * 3600", sh)
        self.assertIn("timeout --signal=TERM --kill-after=300", sh)
        self.assertIn("_partial.zip", sh); self.assertIn("_FAILED.zip", sh)
        self.assertIn("c2|c2_smoke|ff_fit|ff_test|ff_smoke)", sh); self.assertIn("trap finish EXIT", sh)
        self.assertIn("c1c_night)", sh)  # older stages kept

    def test_manifest(self):
        y = (ROOT / "kaggle-run.yml").read_text()
        if 'STAGE=c2 ' not in y:  # the manifest moved on to the FF round (tests/test_ff.py checks it)
            self.skipTest("kaggle-run.yml is not a c2 round")
        self.assertIn('run: "STAGE=c2 bash run_kaggle.sh {session}"', y)
        self.assertRegex(y, r"\nsessions: (14|\[[0-9, ]+\])"); self.assertIn("budget_hours: 11.5", y)  # c2-r5: a list
        self.assertIn('secrets: ["HF_TOKEN"]', y)
        for k in SESSIONS:
            self.assertTrue((CONF / f"c2_s{k}.json").exists())


class Prefetch(unittest.TestCase):
    def test_bin_kept_only_without_safetensors_beside_it(self):
        from parpar.c2.driver import wanted_files
        got = wanted_files(["config.json", "model.safetensors", "pytorch_model.bin", "2_Dense/pytorch_model.bin",
                            "onnx/model.onnx", "original/consolidated.pth", "tokenizer.json"])
        self.assertEqual(got, ["config.json", "model.safetensors", "2_Dense/pytorch_model.bin", "tokenizer.json"])


class ReviewFixes(unittest.TestCase):
    def test_oracle_lexicon_named_and_listed_as_oracle(self):
        self.assertEqual(config.BAN_LEX, "oracle_lex_tagger")
        self.assertIn("oracle_lex_tagger", summary.ORACLE_ARMS); self.assertIn("ban_gold", summary.ORACLE_ARMS)


    def test_same_session_reference_and_fallback_rules(self):
        for k in (8, 9, 10, 11, 14):
            s = plan.load(CONF / f"c2_s{k}.json")
            self.assertEqual(s["families"]["qwen7b_ref"]["arms"], ["ban_tagger"])
        s4 = plan.load(CONF / "c2_s10.json")
        self.assertTrue(s4["families"]["aya8b"]["skip_if_fallback"])
        self.assertEqual(s4["stop_session_if_fallback"], ["gate_aya8b"])
        s5 = plan.load(CONF / "c2_s12.json")
        self.assertEqual(s5["taggers"]["xlmr"]["train_seed_offset"], 1000)  # explicit noise rerun: other seed
        for k in (1, 2, 5, 8, 9, 10, 11, 13, 14):
            self.assertNotIn("train_seed_offset", plan.load(CONF / f"c2_s{k}.json")["taggers"]["xlmr"])

    def test_gptoss_guarded(self):
        s8 = plan.load(CONF / "c2_s11.json")
        g = s8["families"]["gptoss20b"]
        self.assertTrue(all(c["require_quantized"] for c in g["candidates"]))
        self.assertEqual([c["dtype"] for c in g["candidates"]], ["auto"])  # c2-r5: fp16 dropped (PTXAS sm_89 on T4)
        gate = next(j for j in plan.build(s8) if j.id == "gate_gptoss20b")
        self.assertEqual(gate.max_s, 2400)

    def test_check_quantized_on_gpu(self):
        """transformers 5.x layout (c2-r2 s11/s14 false negative): Mxfp4GptOssExperts with triton tensors attached by
        setattr + *_precision_config, no *_blocks tensors; dequantised = GptOssExperts with nn.Parameters."""
        class Dev:
            def __init__(self, t): self.type = t
        class P:
            def __init__(self, t): self.device = Dev(t)
        class Storage:
            def __init__(self, t): self.data = P(t)
        class Tri:
            def __init__(self, t): self.storage = Storage(t)
        Mx = type("Mxfp4GptOssExperts", (), {})
        Dq = type("GptOssExperts", (), {})

        def mx(dev="cuda"):
            m = Mx(); m._parameters = {"gate_up_proj_bias": 0}
            m.gate_up_proj, m.down_proj = Tri(dev), Tri(dev)
            m.gate_up_proj_precision_config = m.down_proj_precision_config = object()
            return m

        def dq():
            m = Dq(); m._parameters = {"gate_up_proj": 0, "down_proj": 0}
            return m

        class M:
            def __init__(self, mods, dev="cuda", dmap=None):
                self.mods, self.dev, self.hf_device_map = mods, dev, dmap or {"": 0}
            def parameters(self): return [P(self.dev)]
            def buffers(self): return []
            def modules(self): return [self] + self.mods
        llm.check_quantized_on_gpu(M([mx(), mx()]))
        with self.assertRaises(RuntimeError):
            llm.check_quantized_on_gpu(M([mx(), dq()]))                                # dequantised
        with self.assertRaises(RuntimeError):
            llm.check_quantized_on_gpu(M([mx()], dmap={"a": 0, "b": "cpu"}))           # offloaded
        with self.assertRaises(RuntimeError):
            llm.check_quantized_on_gpu(M([mx("cpu")]))                                 # triton storage off GPU
        with self.assertRaises(RuntimeError):
            llm.check_quantized_on_gpu(M([]))                                          # not a MoE
        legacy = Dq(); legacy.gate_up_proj_blocks = 0                                   # older transformers layout
        llm.check_quantized_on_gpu(M([legacy]))

    def test_spans_hash_is_canonical(self):
        a = {"FR|1": {"span": "x", "forms": ["x"], "source": "tagger"}, "HE|2": {"span": "y", "forms": [], "source": "t"}}
        b = dict(reversed(list(a.items())))
        self.assertEqual(assemble.spans_hash(a), assemble.spans_hash(b))
        self.assertNotEqual(assemble.spans_hash(a), assemble.spans_hash({**a, "FR|1": {"span": "x", "forms": ["z"]}}))

    def test_generator_compared_with_same_session_reference_and_oracle_table(self):
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t3:
            for s in (42, 123):
                for l in LANGS13:
                    v = [50 + (i % 5) for i in range(10)]
                    _cell(t1, s, "qwen2.5-7b", "z3_zs_ban", l, v)
                    _cell(t1, s, "qwen2.5-7b", "ban_tagger", l, v)
                    _cell(t1, s, "qwen2.5-7b", "oracle_lex_tagger", l, [x + 1 for x in v])
                    _cell(t3, s, "qwen2.5-7b", "ban_tagger", l, [x + 1 for x in v])
                    _cell(t3, s, "qwen2.5-14b", "ban_tagger", l, [x + 3 for x in v])
            r = summary.summarize([("s1", t1), ("s3", t3)], reps=100)
            self.assertIn("s3:qwen2.5-14b:ban_tagger vs s3:qwen2.5-7b:ban_tagger", r["comparisons"])
            self.assertAlmostEqual(r["decisions"]["d_generator"]["s3:qwen2.5-14b:ban_tagger"]["diff"], 2.0)
            md = summary.to_markdown(r)
            head, orc = md.split("## ORACLE")[0], md.split("## ORACLE")[1].split("## Paired")[0]
            self.assertNotIn("oracle_lex_tagger", head)  # never in the system rows
            self.assertIn("oracle_lex_tagger", orc)

    def test_run_script_term_and_cache(self):
        sh = (ROOT / "run_kaggle.sh").read_text()
        self.assertIn('wait "$DRV"', sh); self.assertIn("trap on_term TERM INT", sh)
        self.assertIn("HF_HOME:-/kaggle/temp/hf", sh); self.assertIn('HF_HUB_CACHE="$HF_HOME/hub"', sh)


def _fake_driver(fail=(), dur=0.05, hang=()):
    import subprocess
    from parpar.c2 import driver

    class F(driver.Driver):
        zips = 0

        def prefetch(self, repo): return True
        def run_hook(self, job): pass
        def summary(self, reps=2000): pass

        def zip_partial(self, force=False):
            F.zips += 1

        def launch(self, job, gpus):
            st = self.state[job.id]
            rc = 1 if job.id in fail else 0
            if job.candidates and rc == 0:
                (self.root / "chosen").mkdir(parents=True, exist_ok=True)
                (self.root / "chosen" / f"{job.gate}.json").write_text(json.dumps({"spec": job.candidates[st["cand"]]}))
            d = 30 if job.id in hang else dur
            lf = open(self.root / "logs" / f"{job.id}.log", "a")
            p = subprocess.Popen([sys.executable, "-c", f"import time,sys; time.sleep({d}); sys.exit({rc})"], stdout=lf,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            self.running[job.id] = (p, time.time(), gpus, lf)
            st.update(status="running")
    return F


class DriverLoop(unittest.TestCase):
    def _run(self, cfg, **kw):
        from parpar.c2 import driver
        F = _fake_driver(**kw)
        old_n, old_sleep = driver.n_gpus, driver.time.sleep
        driver.n_gpus = lambda: 2
        driver.time.sleep = lambda s: old_sleep(0.01)
        env = dict(os.environ)
        try:
            os.environ.update(SESSION_T0=str(time.time()), HARD_STOP=str(time.time() + 3600))
            with tempfile.TemporaryDirectory() as t:
                d = F(plan.load(CONF / cfg), CONF / cfg, Path(t) / "c2", t, None)
                rc = d.run()
                return d, rc, F.zips
        finally:
            driver.n_gpus, driver.time.sleep = old_n, old_sleep
            os.environ.clear(); os.environ.update(env)

    def test_partial_zip_after_every_job(self):
        d, rc, zips = self._run("c2_s2.json")
        self.assertEqual(rc, 0)
        n_jobs = sum(1 for v in d.state.values() if v["status"] == "ok")
        self.assertGreaterEqual(zips, n_jobs)

    def test_gate_time_limit_then_graceful_stop(self):
        d, rc, _ = self._run("c2_s11.json", hang=("gate_gptoss20b",))
        self.assertEqual(rc, 8)  # PARTIAL: the session's reason to exist (gpt-oss) is gone, never 'done'
        self.assertEqual(d.state["gate_gptoss20b"]["status"], "failed")
        self.assertEqual(d.state["gate_gptoss20b"]["cand"], 0)  # c2-r5: one candidate left (bf16 activations)
        self.assertTrue(all(v["status"] in ("ok", "failed", "skipped") for v in d.state.values()))

    def setUp(self):
        from parpar.c2 import plan as pl
        self._orig_build = pl.build

        def build(scfg, smoke_only=False):  # time limit of 0.3 s instead of 2400 s for the test
            js = self._orig_build(scfg, smoke_only)
            for j in js:
                if j.max_s:
                    j.max_s = 0.3
            return js
        pl.build = build

    def tearDown(self):
        from parpar.c2 import plan as pl
        pl.build = self._orig_build


class DriverDeadline(unittest.TestCase):
    def test_job_not_started_when_it_would_cross_hard_stop(self):
        from parpar.c2 import driver
        scfg = plan.load(CONF / "c2_s1.json")
        with tempfile.TemporaryDirectory() as t:
            env = dict(os.environ)
            os.environ.update(SESSION_T0=str(time.time()), HARD_STOP=str(time.time() + 60))
            try:
                d = driver.Driver(scfg, CONF / "c2_s1.json", Path(t) / "c2", t, None)
            finally:
                os.environ.clear(); os.environ.update(env)
            d.start_ready()  # every prior is far above 60 s / 1.3: nothing may start, nothing is launched
            self.assertFalse(d.running)
            self.assertEqual(d.state["gate_scorer"]["status"], "skipped_deadline")
            self.assertEqual(d.state["gate_tagger_xlmr"]["status"], "skipped")  # needs the scorer gate
            self.assertEqual(d.state["tag_xlmr_s42_f0"]["status"], "skipped")  # its gate did not run
            self.assertEqual(d.exit_code(), 0)  # a budget stop is not a failure


if __name__ == "__main__":
    unittest.main()
