"""c2-r2 hardening: namespaced BERTScore id, fatal shared downloads, scorer gate first, language-aware token budget,
truncation metrics, SFT training check, pinned environment, session map. Pure python, seconds, no downloads."""
import json
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CONF = ROOT / "configs"

from parpar import metrics  # noqa: E402
from parpar.c1 import evalphase, gen  # noqa: E402
from parpar.c2 import jobs, plan, sft  # noqa: E402

SESSIONS = range(1, 15)


class Scorer(unittest.TestCase):
    def test_bertscore_id_namespaced_with_explicit_layers(self):
        self.assertEqual(metrics.BERT_MODEL, "google-bert/bert-base-multilingual-cased")
        self.assertEqual(metrics.BERT_LAYERS, 9)
        src = (ROOT / "src/parpar/metrics.py").read_text()
        self.assertNotIn('model_type="bert-base-multilingual-cased"', src)
        self.assertEqual(src.count("num_layers=BERT_LAYERS"), 2)

    def test_every_hf_id_is_namespaced(self):
        ids = list(plan.COMMON_MODELS)
        for k in SESSIONS:
            s = plan.load(CONF / f"c2_s{k}.json")
            ids += [t["hf"] for t in s.get("taggers", {}).values()]
            for f in s.get("families", {}).values():
                ids += [c["hf"] for c in f["candidates"]]
            if s.get("sft"):
                ids += [c["hf"] for c in s["sft"]["candidates"]]
        self.assertTrue(all(re.fullmatch(r"[\w.-]+/[\w.-]+", i) for i in ids), [i for i in ids if "/" not in i])

    def test_scorer_gate_first_and_required_by_every_gate(self):
        for k in SESSIONS:
            js = plan.build(plan.load(CONF / f"c2_s{k}.json"))
            self.assertEqual(js[0].id, "gate_scorer")
            self.assertFalse(js[0].optional)
            for j in js[1:]:
                if j.gate:
                    self.assertIn("gate_scorer", j.requires, (k, j.id))

    def test_shared_model_download_failure_aborts(self):
        from parpar.c2 import driver

        class F(driver.Driver):
            def prefetch(self, repo):
                self.fetch_fail[repo] = "404"
                return False
            def zip_partial(self, force=False): pass
        env = dict(os.environ)
        try:
            os.environ.update(SESSION_T0=str(time.time()), HARD_STOP=str(time.time() + 3600))
            with tempfile.TemporaryDirectory() as t:
                d = F(plan.load(CONF / "c2_s2.json"), CONF / "c2_s2.json", Path(t) / "c2", t, None)
                self.assertEqual(d.run(), 7)
                self.assertFalse(d.running)
                self.assertTrue(all(v["status"] == "skipped" for v in d.state.values()))
        finally:
            os.environ.clear(); os.environ.update(env)


class Budget(unittest.TestCase):
    def test_language_aware_budget(self):
        cfg = {"max_new_tokens": 512, "mnt_ratio": 2.5, "mnt_floor": 64, "mnt_extra": 0}
        self.assertEqual(gen.budget_for(10, cfg), 64)
        self.assertEqual(gen.budget_for(100, cfg), 250)   # a long Georgian sentence: far above the old 96
        self.assertEqual(gen.budget_for(400, cfg), 512)
        self.assertEqual(gen.budget_for(100, {**cfg, "mnt_extra": 512, "max_new_tokens": 1280}), 762)
        self.assertEqual(gen.budget_for(100, {"max_new_tokens": 96}), 96)  # C1-C1c configs unchanged

    def test_every_arm_shares_the_budget(self):
        want = jobs.GEN_BUDGET
        for k in SESSIONS:
            s = plan.load(CONF / f"c2_s{k}.json")
            for name, f in s.get("families", {}).items():
                b = jobs.gen_budget(f)
                self.assertEqual(b["mnt_ratio"], 2.5, (k, name))
                if name != "gptoss20b":  # gpt-oss adds its reasoning channel on top of the same answer budget
                    self.assertEqual(b, want, (k, name))
            if s.get("sft"):
                self.assertEqual(jobs.gen_budget(s["sft"]), want)
        src = (ROOT / "src/parpar/c2/sft.py").read_text()
        self.assertNotIn('"max_new_tokens": 96', src)

    def test_end_punct_missing(self):
        self.assertEqual(evalphase.stats_end_punct_missing(["Il pleut", "Il pleut."], ["Il pleut.", "Il pleut."]), 0.5)
        self.assertEqual(evalphase.stats_end_punct_missing(["a"], ["no punct"]), 0.0)
        self.assertEqual(evalphase.stats_end_punct_missing(['Il a dit « oui ».'], ['Il a dit « non ».']), 0.0)


class SFTCheck(unittest.TestCase):
    def test_training_check(self):
        lc = {"loss_ratio_max": 0.7, "loss_abs_max": 0.8}
        base = {"nonfinite_micro": 0, "n_micro": 1000, "loss_first": 1.02}
        self.assertTrue(sft.training_ok({**base, "loss_last": 0.30}, lc, False)[0])
        self.assertFalse(sft.training_ok({**base, "loss_last": 0.95}, lc, False)[0])   # did not learn
        self.assertFalse(sft.training_ok({**base, "loss_last": float("nan")}, lc, False)[0])
        self.assertTrue(sft.training_ok({**base, "loss_last": 0.99}, lc, True)[0])     # smoke: finite is enough
        self.assertFalse(sft.training_ok({**base, "loss_last": 0.3, "nonfinite_micro": 300}, lc, False)[0])

    def test_sft_sessions_models_and_smoke_steps(self):
        for k, hf in ((2, "Qwen/Qwen2.5-7B-Instruct"), (5, "meta-llama/Llama-3.1-8B-Instruct")):
            s = plan.load(CONF / f"c2_s{k}.json")["sft"]
            self.assertEqual(s["candidates"][0]["hf"], hf)
            self.assertEqual(s["smoke_steps"], 2)
            self.assertEqual(s["max_len"], 256)


class Environment(unittest.TestCase):
    def test_pins_exact_and_no_upgrade_in_c2(self):
        req = (ROOT / "requirements-kaggle-c2.txt").read_text().splitlines()
        pins = [l for l in req if l.strip() and not l.startswith("#")]
        self.assertTrue(all(re.fullmatch(r"[\w.-]+==[\w.]+", l) for l in pins), pins)
        self.assertIn("huggingface_hub==2.5.0", pins)
        sh = (ROOT / "run_kaggle.sh").read_text()
        c2 = sh[sh.index("  c2|c2_smoke)\n    # C2"):]
        self.assertNotIn("install -q -U", c2.split("timeout --signal")[0])
        self.assertIn("pip freeze", c2)
        self.assertIn("requirements-kaggle-c2.txt", c2)


class Sessions(unittest.TestCase):
    def test_sessions_valid_short_and_manifest(self):
        for k in SESSIONS:
            s = plan.load(CONF / f"c2_s{k}.json")
            self.assertEqual(plan.validate(s), [], k)
            self.assertLessEqual(plan.est_hours(s), 6.0, k)
        y = (ROOT / "kaggle-run.yml").read_text()
        self.assertRegex(y, r"\nsessions: 14\b")
        self.assertIn('secrets: ["HF_TOKEN"]', y)


if __name__ == "__main__":
    unittest.main()
