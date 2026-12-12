"""FF (final fit): inputs, submission writer/validator, local packaging, job plans, private-repo helpers (fake API),
shard balance, driver hooks. Pure python, seconds, no downloads, no model."""
import io
import json
import os
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CONF = ROOT / "configs"

from parpar import data  # noqa: E402
from parpar.c1.config import LANGS13  # noqa: E402
from parpar.ff import hub, inputs, jobs_ff, local_package, plan_ff, submission, tagger_ff  # noqa: E402

HAVE_DATA = (data.DATA / "FR" / "train.json").exists()


def cfg(name):
    return json.loads((CONF / name).read_text(encoding="utf-8"))


def blind(prefix, n):
    return [{"source_sent_id": f"{prefix}-{i}", "raw_text": f"Sentence {i} of {prefix}."} for i in range(n)]


def write_tree(base, folders):
    for f, items in folders.items():
        p = Path(base) / f / "test.blind.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(items), encoding="utf-8")


class TestInputs(unittest.TestCase):
    def test_lang_code(self):
        self.assertEqual(inputs.lang_code("PT-BR"), "PT")
        self.assertEqual(inputs.lang_code("pt"), "PT")
        self.assertEqual(inputs.lang_code("EN"), "EN")
        self.assertEqual(inputs.lang_code("IT"), "IT")
        self.assertEqual(inputs.lang_code("fr_test"), "FR")
        self.assertEqual(inputs.lang_code("XX"), "XX")

    def test_find_and_stage(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t) / "clone" / "par-parseme"
            write_tree(base, {"FR": blind("fr", 3), "PT-BR": blind("pt", 2), "trial/EN": blind("x", 1)})
            (base / "EN").mkdir()  # folder without a blind file: ignored
            found = inputs.find_blind_files(Path(t) / "clone")  # clone root accepted
            self.assertEqual(sorted(found), ["FR", "PT-BR"])
            man = inputs.stage(found, Path(t) / "staged", "gitlab")
            self.assertEqual(man["folders"]["PT-BR"]["lang"], "PT")
            self.assertEqual(man["folders"]["FR"]["n"], 3)
            self.assertIn("IT", man["missing_expected"])
            self.assertEqual(man["problems"], [])
            st = inputs.staged(Path(t) / "staged")
            self.assertEqual(st["PT-BR"][0], "PT")
            self.assertEqual(len(st["FR"][1]), 3)

    def test_stage_problems(self):
        with tempfile.TemporaryDirectory() as t:
            dup = blind("fr", 2) + blind("fr", 1)
            write_tree(t, {"FR": dup, "fr2": blind("f", 1), "PT": [{"source_sent_id": 1}]})
            man = inputs.stage(inputs.find_blind_files(t), Path(t) / "s", "env")
            txt = " ".join(man["problems"])
            self.assertIn("duplicate", txt)
            self.assertIn("needs string", txt)

    def test_locate_env(self):
        with tempfile.TemporaryDirectory() as t:
            write_tree(t, {"EN": blind("en", 2)})
            old = os.environ.get("FF_TEST_DIR")
            os.environ["FF_TEST_DIR"] = t
            try:
                src, found = inputs.locate_test({"order": ["env", "gitlab"]}, log=lambda *a: None)
            finally:
                os.environ.pop("FF_TEST_DIR") if old is None else os.environ.__setitem__("FF_TEST_DIR", old)
            self.assertEqual((src, sorted(found)), ("env", ["EN"]))

    @unittest.skipUnless(HAVE_DATA, "task data not on disk")
    def test_labelled_items(self):
        pairs = inputs.labelled_items()
        n13 = sum(len(data.usable(data.read_json(data.split_paths(l, "train")[0]))) for l in LANGS13)
        self.assertEqual(sum(1 for l, _ in pairs if l in LANGS13 and l != "FR") +
                         sum(1 for l, it in pairs if l == "FR"), len([1 for l, _ in pairs if l in LANGS13]))
        self.assertGreaterEqual(sum(1 for l, _ in pairs if l in LANGS13), n13)  # + new trial FR sentences
        keys = [(l, it["source_sent_id"]) for l, it in pairs]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertGreater(sum(1 for l, _ in pairs if l == "EN"), 0)  # trial EN = the only English labels
        self.assertEqual(inputs.labelled_digest(pairs), inputs.labelled_digest(inputs.labelled_items()))
        only13 = inputs.labelled_items(trial_langs=())
        self.assertEqual(len(only13), n13)

    @unittest.skipUnless(HAVE_DATA, "task data not on disk")
    def test_rehearsal_matches_scorer_sample(self):
        from parpar.c1 import common
        rc = cfg("ff_fit.json")["rehearsal"]
        items = inputs.rehearsal_items(rc)
        self.assertEqual(sorted(items), sorted(LANGS13 + ["EN"]))
        c = {"split": "train", "n_per_lang": rc["n_per_lang"], "seed": rc["seed"]}
        for l in LANGS13:  # the c1 scorer re-draws the same sentences (score_phase uses common.sample_items)
            self.assertEqual([x["source_sent_id"] for x in items[l]],
                             [x["source_sent_id"] for x in common.sample_items(c, l)[0]])
        with tempfile.TemporaryDirectory() as t:
            man = inputs.write_rehearsal(rc, Path(t) / "input")
            self.assertEqual(man["missing_expected"], [])
            self.assertEqual(man["folders"]["EN"]["n"], 3)


class TestSubmission(unittest.TestCase):
    def setUp(self):
        self.st = {"FR": ("FR", blind("fr", 3)), "PT-BR": ("PT", blind("pt", 2))}
        self.preds = {f: [f"para {i}" for i in range(len(v[1]))] for f, v in self.st.items()}
        self.lay = submission.layout_of({})

    @unittest.skipUnless(HAVE_DATA, "organizers' schema not on disk")
    def test_valid_roundtrip_and_layout(self):
        with tempfile.TemporaryDirectory() as t:
            z = Path(t) / "s.zip"
            members = submission.write(self.preds, self.st, self.lay, z, files_dir=Path(t) / "files")
            self.assertEqual(members, ["FR/test.system.json", "PT-BR/test.system.json"])
            errs, warns, info = submission.validate_zip(z, self.st, self.lay, expected_langs=["FR", "PT"])
            self.assertEqual(errs, [])
            self.assertEqual(info["langs"], ["FR", "PT"])
            body = json.loads((Path(t) / "files" / "FR" / "test.system.json").read_text(encoding="utf-8"))
            self.assertEqual(body[0], {"source_sent_id": "fr-0", "prediction": "para 0"})
            z2 = Path(t) / "s2.zip"
            submission.write(self.preds, self.st, self.lay, z2)
            self.assertEqual(z.read_bytes(), z2.read_bytes())  # deterministic
            lay = submission.layout_of({"path_template": "{lang_lower}.test.system.json"})
            submission.write(self.preds, self.st, lay, z2)
            self.assertEqual(sorted(zipfile.ZipFile(z2).namelist()), ["fr.test.system.json", "pt.test.system.json"])
            self.assertEqual(submission.validate_zip(z2, self.st, lay)[0], [])

    @unittest.skipUnless(HAVE_DATA, "organizers' schema not on disk")
    def test_rejects(self):
        with tempfile.TemporaryDirectory() as t:
            z = Path(t) / "s.zip"
            ok = {f: json.dumps(submission.predictions_file(v[1], self.preds[f])) for f, v in self.st.items()}
            fr = submission.predictions_file(self.st["FR"][1], self.preds["FR"])
            cases = {
                "order": {"FR/test.system.json": json.dumps(fr[::-1])},
                "empty": {"FR/test.system.json": json.dumps([{**fr[0], "prediction": " "}] + fr[1:])},
                "short": {"FR/test.system.json": json.dumps(fr[:-1])},
                "extra": {"README.txt": "x"},
                "macosx": {"__MACOSX/FR/._test.system.json": "x"},
                "notjson": {"FR/test.system.json": "{"},
            }
            for name, over in cases.items():
                files = {f"{f}/test.system.json": b for f, b in ok.items()}
                files.update(over)
                submission.build_zip(files, z)
                errs, _, _ = submission.validate_zip(z, self.st, self.lay)
                self.assertTrue(errs, name)

    @unittest.skipUnless(HAVE_DATA, "organizers' schema not on disk")
    def test_missing_language(self):
        with tempfile.TemporaryDirectory() as t:
            z = Path(t) / "s.zip"
            submission.write({"FR": self.preds["FR"]}, self.st, self.lay, z)
            errs, warns, _ = submission.validate_zip(z, self.st, self.lay, expected_langs=["FR", "PT", "IT"])
            self.assertEqual(errs, [])
            self.assertTrue(any("missing" in w for w in warns))
            strict = submission.layout_of({"require_all": True})
            errs, _, _ = submission.validate_zip(z, self.st, strict, expected_langs=["FR", "PT"])
            self.assertTrue(any("expected languages missing" in e for e in errs))

    @unittest.skipUnless(HAVE_DATA, "organizers' schema not on disk")
    def test_org_validator_hook(self):
        with tempfile.TemporaryDirectory() as t:
            z = Path(t) / "s.zip"
            lay = submission.layout_of({"org_validator": [sys.executable, "-c",
                                                          "import json,sys; d=json.load(open(sys.argv[1])); "
                                                          "sys.exit(0 if len(d) < 3 else 4)", "{file}"]})
            submission.write(self.preds, self.st, lay, z)
            errs, _, _ = submission.validate_zip(z, self.st, lay, workdir=Path(t) / "w")
            self.assertEqual(len(errs), 1)  # FR has 3 rows -> the fake organizers' checker exits 4
            self.assertIn("exit 4", errs[0])


@unittest.skipUnless(HAVE_DATA, "organizers' schema not on disk")
class TestLocalPackage(unittest.TestCase):
    def make_session_zip(self, path, folders, setname="test", preds=None):
        with zipfile.ZipFile(path, "w") as z:
            for f, items in folders.items():
                z.writestr(f"ff/{setname}/input/{f}/test.blind.json", json.dumps(items))
                if preds is None or f in preds:
                    p = [{"source_sent_id": it["source_sent_id"], "prediction": "p " + it["raw_text"]} for it in items]
                    z.writestr(f"ff/{setname}/pred/{f}/test.system.json", json.dumps(p))
                    z.writestr(f"ff/{setname}/pred/{f}/meta.json", "{}")

    def test_package_merge_and_validate(self):
        q = lambda *a: None
        with tempfile.TemporaryDirectory() as t:
            fold = {"FR": blind("fr", 2), "EN": blind("en", 1)}
            s1, s2 = Path(t) / "a.zip", Path(t) / "b.zip"
            self.make_session_zip(s1, fold, preds=["FR"])
            self.make_session_zip(s2, fold, preds=["EN"])
            out = Path(t) / "sub.zip"
            rc = local_package.run([str(s1), str(s2)], "test", None, None, out, expected=["FR", "EN"], log=q)
            self.assertEqual(rc, 0)
            self.assertEqual(sorted(zipfile.ZipFile(out).namelist()), ["EN/test.system.json", "FR/test.system.json"])
            self.assertEqual(local_package.run([str(s1)], "test", None, None, out, expected=["FR", "EN"], log=q), 3)
            self.assertEqual(local_package.run([str(s1)], "rehearsal", None, None, out, log=q), 2)
            # an external blind dir whose FR file has other ids: the packaged file no longer matches -> errors
            write_tree(Path(t) / "rel", {"FR": blind("frX", 2)})
            self.assertEqual(local_package.run([str(s1), str(s2)], "test", Path(t) / "rel", None, out,
                                               expected=["FR", "EN"], log=q), 1)


class TestPlan(unittest.TestCase):
    def test_configs_valid(self):
        for name in ("ff_fit.json", "ff_test.json"):
            c = cfg(name)
            self.assertEqual(plan_ff.validate(c), [], name)
            ids = [j.id for j in plan_ff.build(c)]
            self.assertLess(ids.index("gate_scorer"), ids.index("spans"))
            tok = sorted(j.id for j in plan_ff.build(c) if j.token)
            self.assertEqual(tok, ["fetch", "gate_hub", "upload"] if c["mode"] == "fit" else ["fetch", "input"])
            self.assertTrue(c["hf_repo"].startswith("kietnt0603/"))

    def test_fit_order_and_must_run(self):
        c = cfg("ff_fit.json")
        by = {j.id: j for j in plan_ff.build(c)}
        self.assertEqual(by["upload"].requires, ["tag_fit", "gate_hub"])
        self.assertEqual(by["fetch"].requires, ["upload"])  # the rehearsal decodes from the DOWNLOADED tagger
        self.assertIn("fetch", by["spans"].requires)
        self.assertIn("upload", plan_ff.must_run(c))
        smoke = [j.id for j in plan_ff.build(c, smoke_only=True)]
        self.assertEqual(smoke, ["gate_scorer", "gate_writer", "gate_hub", "gate_tagger", "gate_qwen7b"])

    def test_test_mode(self):
        c = cfg("ff_test.json")
        by = {j.id: j for j in plan_ff.build(c)}
        self.assertEqual(by["input"].gate, "input")  # no blind file -> abort
        self.assertEqual(by["fetch"].requires, [])
        self.assertIn("input", by["gate_qwen7b"].requires)  # no blind file -> exit 7 before the 7B is downloaded
        self.assertEqual(by["tag_refit"].after, ["fetch"])
        self.assertNotIn("gate_hub", by)
        self.assertNotIn("score", by)

    def test_frozen_system_enforced(self):
        c = cfg("ff_test.json")
        c["families"]["qwen7b"]["candidates"] = [{"name": "x", "hf": "Qwen/Qwen2.5-14B-Instruct"}]
        c["tagger_seed"] = 7
        c["hf_repo"] = "someone/else"
        probs = " ".join(plan_ff.validate(c))
        for want in ("Qwen2.5-7B", "seed must be 42", "kietnt0603"):
            self.assertIn(want, probs)


class TestShards(unittest.TestCase):
    def test_assign_balanced(self):
        counts = {l: (l, 100) for l in LANGS13 + ["EN", "IT"]}
        sh = jobs_ff.assign_shards(counts, 2)
        load = [sum(100 * jobs_ff.LANG_COST.get(l, 1.0) for l, s in sh.items() if s == i) for i in range(2)]
        self.assertLessEqual(abs(load[0] - load[1]), 200)
        self.assertNotEqual(sh["KA"], sh["EL"])  # the two slowest languages on different GPUs
        self.assertEqual(sh, jobs_ff.assign_shards(dict(reversed(list(counts.items()))), 2))


class FakeApi:
    def __init__(self, exists=True, private=True):
        self.exists, self.private, self.created = exists, private, []

    def repo_info(self, repo, repo_type=None, token=None):
        if not self.exists:
            raise RuntimeError("404 RepositoryNotFoundError")
        return type("I", (), {"private": self.private})()

    def create_repo(self, repo, repo_type=None, private=None, exist_ok=None, token=None):
        self.created.append((repo, private))
        self.exists, self.private = True, bool(private)


class TestHub(unittest.TestCase):
    def setUp(self):
        self._api = hub._api

    def tearDown(self):
        hub._api = self._api

    def test_private_guard(self):
        api = FakeApi(exists=False)
        hub._api = lambda: api
        hub.ensure_private_repo("kietnt0603/x", "t")
        self.assertEqual(api.created, [("kietnt0603/x", True)])
        hub._api = lambda: FakeApi(exists=True, private=False)
        with self.assertRaises(hub.HubError):
            hub.ensure_private_repo("kietnt0603/x", "t")
        hub._api = lambda: FakeApi(exists=False)
        with self.assertRaises(hub.HubError):  # test day: never create, a missing repo is an error
            hub.ensure_private_repo("kietnt0603/x", "t", create=False)

    def test_manifest_verify(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "a"
            d.mkdir()
            (d / "model.safetensors").write_bytes(b"\x00" * 100)
            (d / "tok.json").write_text("{}")
            man = hub.manifest_for(d, {"git_sha": "x"})
            self.assertEqual(sorted(man["files"]), ["model.safetensors", "tok.json"])
            self.assertEqual(hub.verify_folder(d, man), [])
            (d / "tok.json").write_text("{ }")
            self.assertTrue(hub.verify_folder(d, man))
            (d / "model.safetensors").unlink()
            self.assertTrue(any("missing" in p for p in hub.verify_folder(d, man)))

    def test_token_required(self):
        old = {k: os.environ.pop(k, None) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        try:
            with self.assertRaises(hub.HubError):
                hub.token()
        finally:
            for k, v in old.items():
                if v is not None:
                    os.environ[k] = v


class TestPure(unittest.TestCase):
    def test_agreement_and_stats(self):
        a = {"FR|1": {"chosen": [1, 2], "forms": ["x"]}, "FR|2": {"chosen": [0], "forms": []}}
        b = {"FR|1": {"chosen": [1, 2]}, "FR|2": {"chosen": [1]}}
        ag = tagger_ff.agreement(a, b)
        self.assertEqual((ag["n_common"], ag["identical"], ag["rate"]), (2, 1, 0.5))
        st = tagger_ff.span_stats(a, {"FR": ("FR", [{"source_sent_id": "1"}, {"source_sent_id": "2"},
                                                     {"source_sent_id": "3"}])})
        self.assertEqual(st["FR"]["no_span"], 1)
        self.assertEqual(st["FR"]["no_forms"], 1)

    def test_diagnostics(self):
        items = [{"raw_text": "Il a pris part aux festivités."}, {"raw_text": "Une phrase."}]
        preds = ["Il a assisté aux festivités.", "Une phrase."]
        per = [{"forms": ["pris", "part"], "truncated": False}, {"forms": [], "span_missing": True, "truncated": True}]
        d = jobs_ff.diagnostics("FR", items, preds, per)
        self.assertEqual(d["copy_rate"], 0.5)
        self.assertEqual(d["trunc_rate"], 0.5)
        self.assertEqual(d["span_missing_rate"], 0.5)
        self.assertEqual(d["banned_form_left_rate"], 0.0)

    @unittest.skipUnless(HAVE_DATA, "task data not on disk")
    def test_gate_writer_runs(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(jobs_ff.gate_writer(cfg("ff_test.json"), t), 0)
            self.assertTrue(json.loads((Path(t) / "smoke" / "writer" / "writer.json").read_text())["ok"])

    def test_make_input_no_test(self):
        c = cfg("ff_test.json")
        c["test_input"] = {"order": ["env"]}
        old = os.environ.pop("FF_TEST_DIR", None)
        try:
            with tempfile.TemporaryDirectory() as t:
                self.assertEqual(jobs_ff.make_input(c, t, "test"), 7)
        finally:
            if old is not None:
                os.environ["FF_TEST_DIR"] = old


class TestDriver(unittest.TestCase):
    def test_hooks(self):
        from parpar.ff import driver_ff
        env = dict(os.environ)
        try:
            os.environ.update(SESSION_T0=str(time.time()), HARD_STOP=str(time.time() + 3600), HF_TOKEN="secret-x")
            with tempfile.TemporaryDirectory() as t:
                d = driver_ff.FFDriver(cfg("ff_fit.json"), str(CONF / "ff_fit.json"), Path(t) / "ff", t, None)
                self.assertNotIn("HF_TOKEN", os.environ)  # popped by the driver, kept in memory only
                self.assertEqual(d.job_cmd, ("ff", "job"))
                self.assertEqual(d.scfg["must_run"], plan_ff.must_run(d.scfg))
                by = {j.id: j for j in d.jobs}
                e1, e2 = {}, {}
                d.job_env(by["upload"], e1)
                d.job_env(by["tag_fit"], e2)
                self.assertEqual(e1.get("HF_TOKEN"), "secret-x")
                self.assertNotIn("HF_TOKEN", e2)
                self.assertEqual(d.priors.est("dec"), plan_ff.priors(d.scfg)["dec"])
                # decode prior from a gate file + staged input
                (Path(t) / "ff" / "chosen").mkdir(parents=True)
                (Path(t) / "ff" / "chosen" / "qwen7b.json").write_text(json.dumps(
                    {"gen_s": 400.0, "gate_n": 8, "gate_langs": ["FR", "HE", "KA"], "gen_batch": 8,
                     "model_status": {"q": {"load_s": 40.0}}}))
                man = {"folders": {l: {"lang": l, "n": 100} for l in LANGS13 + ["EN", "IT"]}}
                p = Path(t) / "ff" / "rehearsal" / "input" / "input_manifest.json"
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps(man))
                d.after_ok(by["input"])
                self.assertGreater(d.priors.est("dec"), 120 * 8 * 7)  # 120 s per batch x >= 7 langs x 13 batches
        finally:
            os.environ.clear()
            os.environ.update(env)


if __name__ == "__main__":
    unittest.main()


class FakeTok:
    """Character-level stand-in for a tokenizer (ids = code points)."""
    eos_token_id = pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class FakeChat:
    load_s = 0.0

    def __init__(self, spec):
        self.spec, self.tok, self.calls = spec, FakeTok(), []

    def probe(self):
        return True, "fake"

    def generate(self, convs, max_new_tokens=96, bans=None, bs=8, **kw):
        self.calls.append((len(convs), bans is not None))
        self.last_truncated = [False] * len(convs)
        return [[f"Rewritten: {c[-1]['content'].split('Sentence: ')[-1].upper()}"] for c in convs]

    def unload(self):
        pass


@unittest.skipUnless(HAVE_DATA, "organizers' schema not on disk")
class TestTestDayPathFake(unittest.TestCase):
    """The test-day path after the model calls: staged blind test -> spans file -> decode (fake generator, real
    prompts/ban/budget/writer code) -> package + validator -> local packaging of the session folder."""

    def test_end_to_end(self):
        from parpar.c1 import llm
        c = cfg("ff_test.json")
        real = llm.Chat
        llm.Chat = FakeChat
        q = lambda *a: None
        try:
            with tempfile.TemporaryDirectory() as t:
                root = Path(t) / "work" / "ff"
                src = Path(t) / "release"
                folders = {f: blind(f.lower(), 3) for f in LANGS13 + ["EN", "IT"]}
                folders["PT-BR"] = folders.pop("PT")
                write_tree(src, folders)
                os.environ["FF_TEST_DIR"] = str(src)
                try:
                    self.assertEqual(jobs_ff.make_input({**c, "test_input": {"order": ["env"]}}, root, "test"), 0)
                finally:
                    os.environ.pop("FF_TEST_DIR")
                st = inputs.staged(root / "test" / "input")
                sp = {f"{l}|{it['source_sent_id']}": {"span": "Sentence", "forms": ["sentence"], "source": "tagger",
                                                     "units": [[0, 8]], "probs": [0.9], "chosen": [0]}
                      for f, (l, its) in st.items() for it in its}
                tagger_ff.write_spans(root / "test" / "spans.json", sp)
                (root / "chosen").mkdir(parents=True)
                (root / "chosen" / "qwen7b.json").write_text(json.dumps({"spec": c["families"]["qwen7b"]["candidates"][0]}))
                self.assertEqual(jobs_ff.decode(c, root, "test", (0, 2)), 0)
                self.assertEqual(jobs_ff.decode(c, root, "test", (1, 2)), 0)
                meta = json.loads((root / "test" / "pred" / "PT-BR" / "meta.json").read_text())
                self.assertEqual(meta["lang"], "PT")
                self.assertTrue(all(p["n_banned"] > 0 for p in meta["per_sentence"]))  # the ban was built
                self.assertEqual(jobs_ff.package(c, root, "test"), 0)
                rep = json.loads((root / "test" / "report.json").read_text())
                self.assertEqual(rep["errors"], [])
                z = zipfile.ZipFile(root / "test" / "submission" / "submission.zip")
                self.assertIn("PT-BR/test.system.json", z.namelist())
                self.assertEqual(len(z.namelist()), 15)
                out = Path(t) / "sub.zip"
                self.assertEqual(local_package.run([str(Path(t) / "work")], "test", src, c["submission"], out, log=q), 0)
                # a language that never decoded -> PARTIAL (exit 8)
                import shutil
                shutil.rmtree(root / "test" / "pred" / "IT")
                self.assertEqual(jobs_ff.package(c, root, "test"), 8)
        finally:
            llm.Chat = real


class TestScriptAndManifests(unittest.TestCase):
    def test_run_kaggle_ff_stage(self):
        sh = (ROOT / "run_kaggle.sh").read_text()
        ff = sh[sh.index("  ff_fit|ff_test|ff_smoke)"):]
        self.assertIn("c2_env", ff)  # same pinned environment as the last good round
        self.assertIn('configs/ff_test.json', ff)
        self.assertIn("timeout --signal=TERM --kill-after=300", ff)
        self.assertIn("parpar ff run", ff)
        self.assertIn("FF_ART_DIR", ff)
        self.assertIn("c2|c2_smoke|ff_fit|ff_test|ff_smoke)", sh)  # final / FAILED zip naming

    def test_manifests(self):
        y = (ROOT / "kaggle-run.yml").read_text()
        t = (CONF / "kaggle-run.ff_test.yml").read_text()
        self.assertIn('run: "STAGE=ff_fit bash run_kaggle.sh {session}"', y)
        self.assertIn("sessions: [1]", y)
        self.assertIn('run: "STAGE=ff_test bash run_kaggle.sh {session}"', t)
        self.assertIn("sessions: [2]", t)
        for m in (y, t):
            self.assertIn('secrets: ["HF_TOKEN"]', m)
            self.assertIn("budget_hours: 11.5", m)
            self.assertIn("accelerator: gpu", m)
        self.assertEqual(cfg("ff_fit.json")["session"], 1)
        self.assertEqual(cfg("ff_test.json")["session"], 2)


class TestSplitSessions(unittest.TestCase):
    def test_session_langs(self):
        c = cfg("ff_test.json")
        sl = c["session_langs"]
        self.assertEqual(sorted(sl["3"] + sl["4"]), sorted(LANGS13 + ["EN", "IT"]))  # a partition of the 15
        self.assertFalse(set(sl["3"]) & set(sl["4"]))
        st = {f: (inputs.lang_code(f), []) for f in ["FR", "PT-BR", "EN", "KA"]}
        old = os.environ.get("FF_SESSION")
        try:
            os.environ["FF_SESSION"] = "3"
            self.assertEqual(sorted(jobs_ff.scoped(c, st)), ["FR", "KA"])
            os.environ["FF_SESSION"] = "4"
            self.assertEqual(sorted(jobs_ff.scoped(c, st)), ["EN", "PT-BR"])
            os.environ["FF_SESSION"] = "2"
            self.assertEqual(jobs_ff.scoped(c, st), st)
        finally:
            os.environ.pop("FF_SESSION", None) if old is None else os.environ.__setitem__("FF_SESSION", old)

    def test_nested_release_folder(self):
        with tempfile.TemporaryDirectory() as t:
            write_tree(Path(t) / "par-parseme" / "test", {"FR": blind("fr", 1), "IT": blind("it", 1)})
            write_tree(Path(t) / "par-parseme" / "trial", {"EN": blind("en", 1)})
            self.assertEqual(sorted(inputs.find_blind_files(t)), ["FR", "IT"])
            self.assertEqual(inputs.find_blind_files(data.DATA) if HAVE_DATA else {}, {})  # nothing before release
