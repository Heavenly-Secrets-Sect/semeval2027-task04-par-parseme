"""c2-r5: gpt-oss-20b draw 42 split over two sessions (shards 0+2 / 1+3 of 4, same-shard Qwen2.5-7B reference), the
decode-time estimator fix (c2-r4: 2 gate languages assumed, x1.5 although KA was in the gate), PARTIAL exit when the
session's purpose was skipped, the mDeBERTa load fix (explicit fp32: transformers 5.x loaded the fp16 checkpoint in
fp16) and the stricter tagger gate / collapse rules, the image pin check. Pure python, seconds, no downloads."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CONF = ROOT / "configs"

from parpar.c1.config import LANGS13  # noqa: E402
from parpar.c2 import harness, plan, summary, tagger  # noqa: E402

GPT = ("c2_s15.json", "c2_s16.json")
# c2-r4 s11 chosen/gptoss20b.json (pre-c2-r5 format: no gen_s, 3 sentences x FR/HE/KA)
R4_CHOSEN = {"gen_s_per_sentence_arm": 101.9615405400594,
             "model_status": {"gpt-oss-20b-mxfp4": {"status": "ok", "load_s": 18.57363533973694}}}


def _driver(cfg):
    from parpar.c2 import driver
    env = dict(os.environ)
    try:
        os.environ.update(SESSION_T0=str(time.time()), HARD_STOP=str(time.time() + 3600))
        t = tempfile.mkdtemp()
        return driver.Driver(plan.load(CONF / cfg), CONF / cfg, Path(t) / "c2", t, None)
    finally:
        os.environ.clear(); os.environ.update(env)


class GptossSplit(unittest.TestCase):
    def test_two_sessions_cover_draw42_disjointly(self):
        seen = []
        for cfg in GPT:
            s = plan.load(CONF / cfg)
            self.assertEqual(plan.validate(s), [], cfg)
            self.assertEqual(s["draws"], [42])
            self.assertEqual(s["taggers"]["xlmr"]["seeds"], [42])
            g = s["families"]["gptoss20b"]
            seen += [l for ls in plan.shard_langs(g).values() for l in ls]
        self.assertEqual(sorted(seen), sorted(LANGS13))  # every language once over the two sessions

    def test_reference_decodes_the_same_rows(self):
        for cfg in GPT:
            s = plan.load(CONF / cfg)
            f = s["families"]
            self.assertEqual(plan.shard_langs(f["qwen7b_ref"]), plan.shard_langs(f["gptoss20b"]), cfg)
            js = [j for j in plan.build(s) if j.kind.startswith("dec:")]
            ref = sorted(j.argv[j.argv.index("--shard") + 1] for j in js if j.kind == "dec:qwen7b_ref")
            gpt = sorted(j.argv[j.argv.index("--shard") + 1] for j in js if j.kind == "dec:gptoss20b")
            self.assertEqual(ref, gpt)
            self.assertEqual(len(gpt), 2)
            self.assertTrue(all(x.endswith("/4") for x in gpt))

    def test_only_bf16_candidate_required_and_gate_real_batch(self):
        for cfg in GPT:
            s = plan.load(CONF / cfg)
            g = s["families"]["gptoss20b"]
            self.assertEqual([c["dtype"] for c in g["candidates"]], ["auto"])
            self.assertTrue(g["candidates"][0]["require_quantized"])
            self.assertFalse(g["optional"])
            self.assertEqual(g["gpus"], 2)
            self.assertIn("KA", g["gate_langs"])
            self.assertEqual(g["gate_n"], g["gen_batch"])
            self.assertEqual(g["max_new_tokens"], 1024)
            self.assertIn("dec_gptoss20b_", s["must_run"])

    def test_validate_rejects_fp16_mxfp4_bad_subset_and_unpaired_rows(self):
        s = json.loads((CONF / "c2_s15.json").read_text())
        s["families"]["gptoss20b"]["candidates"][0]["dtype"] = "float16"
        self.assertTrue(any("sm_75" in p for p in plan.validate(s)))
        s = json.loads((CONF / "c2_s15.json").read_text())
        s["families"]["gptoss20b"]["shard_subset"] = [0, 4]
        self.assertTrue(any("shard_subset" in p for p in plan.validate(s)))
        s = json.loads((CONF / "c2_s15.json").read_text())
        s["families"]["qwen7b_ref"]["shard_subset"] = [1, 3]
        self.assertTrue(any("same_rows" in p for p in plan.validate(s)))

    def test_sessions_planned_under_8_5_h(self):
        for k in (15, 16, 17):
            self.assertLessEqual(plan.est_hours(plan.load(CONF / f"c2_s{k}.json")), 8.5, k)
        y = (ROOT / "kaggle-run.yml").read_text()
        if "STAGE=c2 " not in y:  # the manifest moved on to the FF round
            return
        self.assertIn("sessions: [15, 16, 17]", y)
        self.assertIn("budget_hours: 11.5", y)


class Estimator(unittest.TestCase):
    def test_c2r4_gate_gives_one_shard_under_3h_and_it_fits(self):
        s = plan.load(CONF / "c2_s15.json")
        fc = dict(s["families"]["gptoss20b"], n_per_lang=25)
        est, per_batch = plan.decode_estimate(fc, R4_CHOSEN)
        self.assertAlmostEqual(per_batch, (101.96 * 9 - 18.57) / 3, delta=1)  # ~300 s per batch of <= 4
        # 94 s/sentence floor x 4 languages x 25 sentences + load + 120 s (the measured 7 batches x 4 langs is lower)
        self.assertAlmostEqual(est, 94 * 100 + 18.57 * 1.2 + 120, delta=1)
        self.assertLess(est, 3 * 3600)
        # c2-r4 computed 48,339 s for a whole draw (2 gate languages assumed, x1.5); the job now holds 4 languages
        t0 = 0.0
        hard = harness.hard_stop(t0, 11.5)
        self.assertTrue(harness.can_start(t0 + 1.5 * 3600, est, hard))          # first shard after setup/gates/tagger
        self.assertTrue(harness.can_start(t0 + 1.5 * 3600 + est, est, hard))    # second shard right after

    def test_new_chosen_format_and_lang_factor(self):
        fc = {"arms": ["ban_tagger"], "gate_langs": ["FR", "HE", "KA"], "gate_n": 4, "gen_batch": 4, "shards": 4,
              "n_per_lang": 25}
        ch = {"gen_s": 1218.0, "model_status": {"m": {"load_s": 18.0}}}
        est, pb = plan.decode_estimate(fc, ch)
        self.assertAlmostEqual(pb, 400.0)
        self.assertAlmostEqual(est, 400 * 7 * 4 + 18 * 1.2 + 120)  # KA in the gate: no x1.5
        fc2 = dict(fc, gate_langs=["FR", "HE"])
        ch2 = {"gen_s": 818.0, "model_status": {"m": {"load_s": 18.0}}}
        est2, _ = plan.decode_estimate(fc2, ch2)
        self.assertAlmostEqual(est2, 400 * 7 * 4 * 1.5 + 18 * 1.2 + 120)

    def test_driver_uses_the_fixed_estimator(self):
        d = _driver("c2_s16.json")
        (d.root / "chosen").mkdir(parents=True, exist_ok=True)
        (d.root / "chosen" / "gptoss20b.json").write_text(json.dumps(R4_CHOSEN))
        d.after_ok(d.by_id["gate_gptoss20b"])
        self.assertAlmostEqual(d.priors.est("dec:gptoss20b"), 94 * 100 + 18.57 * 1.2 + 120, delta=1)


class ExitCodes(unittest.TestCase):
    def test_deadline_skip_of_the_purpose_is_partial(self):
        d = _driver("c2_s15.json")
        for j in d.jobs:
            d.state[j.id]["status"] = "ok"
        self.assertEqual(d.exit_code(), 0)
        d.state["dec_gptoss20b_d42_sh2"].update(status="skipped_deadline", reason="est x1.3 > left")
        self.assertEqual(d.exit_code(), 8)  # c2-r4 exited 0 with no gpt-oss row

    def test_required_decode_failure_is_failure(self):
        d = _driver("c2_s16.json")
        for j in d.jobs:
            d.state[j.id]["status"] = "ok"
        d.state["dec_gptoss20b_d42_sh1"]["status"] = "failed"
        self.assertEqual(d.exit_code(), 6)

    def test_mdeb_session_purpose(self):
        s = plan.load(CONF / "c2_s17.json")
        self.assertEqual(plan.validate(s), [])
        self.assertFalse(s["taggers"]["mdeb"]["optional"])
        self.assertFalse(s["taggers"]["mdeb"]["fp16"])
        self.assertNotIn("train_seed_offset", s["taggers"]["xlmr"])
        self.assertEqual(s["families"]["qwen7b"]["arms"], ["ban_tagger", "ban_tagger_mdeb"])
        d = _driver("c2_s17.json")
        for j in d.jobs:
            d.state[j.id]["status"] = "ok"
        d.state["tag_mdeb_s123_f2"]["status"] = "failed"
        self.assertEqual(d.exit_code(), 6)
        d.state["tag_mdeb_s123_f2"]["status"] = "ok"
        d.state["gate_tagger_mdeb"]["status"] = "failed"
        d.abort = "required smoke gate gate_tagger_mdeb failed"
        self.assertEqual(d.exit_code(), 7)


class TaggerChecks(unittest.TestCase):
    def test_load_problems(self):
        ok = {"missing_keys": ["classifier.weight", "classifier.bias"],
              "unexpected_keys": ["deberta.embeddings.word_embeddings._weight", "lm_predictions.lm_head.bias"],
              "mismatched_keys": [], "conversion_errors": {}}
        self.assertEqual(tagger.load_problems(ok, {"torch.float32": 278_000_000}), [])
        # c2-r2 s12 under transformers 5.x dtype="auto": fp16 parameters
        self.assertTrue(tagger.load_problems(ok, {"torch.float16": 278_000_000}))
        miss = dict(ok, missing_keys=["classifier.weight", "deberta.embeddings.word_embeddings.weight"])
        self.assertTrue(any("missing" in p for p in tagger.load_problems(miss, {"torch.float32": 1})))
        mm = dict(ok, mismatched_keys=[("x", (1,), (2,))])
        self.assertTrue(tagger.load_problems(mm, {"torch.float32": 1}))

    def _pred(self, probs):
        return {"FR|1": {"probs": probs}}

    def test_fold_problems(self):
        good = {"nonfinite_steps": 0, "collapsed": False, "inner_dev_f1": 0.78}
        self.assertEqual(tagger.fold_problems(good, self._pred([0.1, 0.9]), False)[0], 0)
        # c2-r2 s12 mDeBERTa smoke: 2 non-finite steps, NaN probabilities -> the gate fails (was > 5 tolerated)
        bad = {"nonfinite_steps": 2, "collapsed": True, "inner_dev_f1": 0.0}
        self.assertEqual(tagger.fold_problems(bad, self._pred([float("nan")]), True)[0], 3)
        self.assertEqual(tagger.fold_problems(dict(good), self._pred([float("nan"), 0.2]), True)[0], 3)
        self.assertEqual(tagger.fold_problems(dict(good, nonfinite_steps=1), self._pred([0.2]), False)[0], 13)
        # twice-collapsed real fold fails the arm (was exit 0); the tiny smoke may collapse (XLM-R smoke F1 0.16)
        col = {"nonfinite_steps": 0, "collapsed": True, "inner_dev_f1": 0.05}
        self.assertEqual(tagger.fold_problems(col, self._pred([0.3]), False)[0], 12)
        self.assertEqual(tagger.fold_problems(col, self._pred([0.3]), True)[0], 0)
        self.assertEqual(tagger.fold_problems(good, {}, True)[0], 3)

    def test_failed_fold_never_assembled_and_fp32_load_in_source(self):
        src = (ROOT / "src/parpar/c2/tagger.py").read_text()
        self.assertIn("dtype=torch.float32", src)
        self.assertIn("output_loading_info=True", src)
        self.assertIn('f"fold{fold}.failed.json"', src)
        self.assertNotIn("AutoModelForTokenClassification.from_pretrained(tcfg[\"hf\"], num_labels=2, **kernel", src)
        from parpar.c2 import assemble
        with tempfile.TemporaryDirectory() as t:
            d = assemble.tagger_dir(t, "mdeb", 42)
            d.mkdir(parents=True)
            for f in range(4):
                (d / f"fold{f}.json").write_text("{}")
            (d / "fold4.failed.json").write_text("{}")
            self.assertFalse(assemble.tagger(t, {"n_folds": 5, "draws": [42]}, "mdeb", 42))
            self.assertFalse((d / "spans.json").exists())


class Ingest(unittest.TestCase):
    def test_two_session_roots_with_one_label_form_a_complete_draw(self):
        """s15 + s16 each hold half of the languages of draw 42; one root label merges them (pairing stays
        same-session per language because both systems come from the same session for every language)."""
        with tempfile.TemporaryDirectory() as t:
            roots = []
            for k, half in ((15, LANGS13[0::2]), (16, LANGS13[1::2])):
                base = Path(t) / f"s{k}" / "draws"
                for model, b in (("gpt-oss-20b-mxfp4", 80.0), ("qwen2.5-7b", 78.0)):
                    for l in half:
                        d = base / "seed42" / model / "ban_tagger" / l
                        d.mkdir(parents=True)
                        (d / "persent.json").write_text(json.dumps({"bert": [b, b], "sids": [f"{l}1", f"{l}2"]}))
                        (d / "score_row.json").write_text(json.dumps({"gate_pass": 0.9}))
                roots.append(("r5gpt", base))
            cells = summary.load(roots)
            for sysid in ("r5gpt:gpt-oss-20b-mxfp4:ban_tagger", "r5gpt:qwen2.5-7b:ban_tagger"):
                self.assertEqual(summary.complete_seeds(cells[sysid]), [42])
            sa = summary.stats(cells["r5gpt:gpt-oss-20b-mxfp4:ban_tagger"])
            sb = summary.stats(cells["r5gpt:qwen2.5-7b:ban_tagger"])
            self.assertAlmostEqual(sa["macro"] - sb["macro"], 2.0)


class Environment(unittest.TestCase):
    def test_image_pins_match_c2r4_and_are_checked(self):
        req = (ROOT / "requirements-kaggle-image.txt").read_text()
        for pin in ("torch==2.11.0+cu130", "triton==3.6.0", "sentencepiece==0.2.2", "protobuf==7.36.2"):
            self.assertIn(pin, req)
        sh = (ROOT / "run_kaggle.sh").read_text()
        self.assertIn("requirements-kaggle-image.txt", sh)
        self.assertIn("Kaggle image differs from c2-r4", sh)
        pins = (ROOT / "requirements-kaggle-c2.txt").read_text()
        self.assertIn("transformers==5.25.1", pins)
        self.assertIn("kernels==0.19.1", pins)


if __name__ == "__main__":
    unittest.main()
