"""FF job bodies (one process each, launched by ff.driver). Exit codes: 0 ok; 6 invalid submission; 7 no test input;
8 partial (languages missing); 9 gate failed; 10 a required file is missing; 11 HF upload/verify failed; 12/13/14
tagger collapsed / non-finite / load check (as c2); 15 span agreement too low.

Folders under the session root (`--root`, = $WORK/ff, zipped): smoke/, chosen/, tagger_fit/, <set>/ with
set = rehearsal | test: input/<FOLDER>/test.blind.json + input_manifest.json, spans.json, pred/<FOLDER>/,
submission/, report.{json,md}. Weights live OUTSIDE the zipped tree, in $FF_ART_DIR (default /kaggle/temp/ff_art):
local/<prefix>/ (fitted), dl/<prefix>/ (downloaded from the private repo), refit/<prefix>/ (test-day fallback)."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .. import data, metrics
from ..c1 import common, config, gen, idiom
from ..c1.config import BAN_TAGGER, LANGS13
from ..c2 import jobs as c2jobs
from . import hub, inputs, submission, tagger_ff

FAMILY = "qwen7b"
LANG_COST = {"KA": 2.0, "EL": 1.5, "HE": 1.2, "JA": 1.2}  # relative decode time per sentence (c2: KA/EL longest)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] [ff] {msg}", flush=True)


def art_dir():
    d = os.environ.get("FF_ART_DIR")
    if d:
        return Path(d)
    return Path("/kaggle/temp/ff_art") if Path("/kaggle/temp").is_dir() else Path("outputs/ff_art")


def prefix(scfg):
    return scfg["hf_prefix"]


def set_dir(root, setname):
    return Path(root) / setname


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _read(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def git_sha():
    if os.environ.get("CI_SHA"):
        return os.environ["CI_SHA"]
    try:
        return subprocess.check_output(["git", "-C", str(data.REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ------------------------------------------------------------------ gates (self-smoke)

def gate_hub(scfg, root):
    """Upload a tiny file to the private repo, list, download, compare, delete (write scope + privacy)."""
    try:
        hub.smoke(scfg["hf_repo"], hub.token(), art_dir() / "scratch" / "smoke", int(time.time()), log=log)
    except Exception as e:
        log(f"!!!!!! HF smoke FAILED: {type(e).__name__}: {str(e)[:300]}")
        _write(Path(root) / "smoke" / "hub.json", {"ok": False, "error": f"{type(e).__name__}"})
        return 11
    _write(Path(root) / "smoke" / "hub.json", {"ok": True, "repo": scfg["hf_repo"]})
    return 0


def gate_writer(scfg, root):
    """Real writer + zip + validator on the organizers' trial blind files (copied source as prediction), plus a
    corrupted zip that the validator must reject."""
    lay = submission.layout_of(scfg.get("submission"))
    found = {f: p for f, p in inputs.find_blind_files(data.DATA / "trial").items()}
    if not found:
        log("!!!!!! writer gate: no trial blind files")
        return 9
    d = Path(root) / "smoke" / "writer"
    man = inputs.stage(found, d / "input", "trial", expected=list(found))
    st = inputs.staged(d / "input")
    preds = {f: [it["raw_text"] for it in items] for f, (l, items) in st.items()}
    z = d / lay["zip_name"]
    submission.write(preds, st, lay, z)
    errs, warns, info = submission.validate_zip(z, st, lay, expected_langs=sorted({l for l, _ in st.values()}))
    bad_preds = {f: v[:-1] for f, v in preds.items()}  # one prediction short: must be rejected
    zb = d / "bad.zip"
    submission.build_zip({submission.member(lay, f, st[f][0]): json.dumps(
        submission.predictions_file(st[f][1][:-1], v)) for f, v in bad_preds.items()}, zb)
    errs_bad, _, _ = submission.validate_zip(zb, st, lay)
    ok = not errs and bool(errs_bad) and not man["problems"]
    _write(d / "writer.json", {"ok": ok, "errors": errs, "warnings": warns, "info": info, "bad_zip_errors": errs_bad[:5]})
    log(f"writer gate {'PASS' if ok else 'FAIL'}: members {info['members']}, errors {errs[:3]}, "
        f"corrupt zip rejected: {bool(errs_bad)}")
    return 0 if ok else 9


def gate_tagger(scfg, root):
    """Train mode on the 160 longest labelled sentences at the real max length/batch, then the real save -> fp16
    safetensors -> strict reload -> predict path, with the agreement check."""
    import torch
    model, tok, info, rc = tagger_ff.fit(scfg, None, smoke=True, log=log)
    _write(Path(root) / "smoke" / "tagger.json", info)
    if rc:
        return rc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = {"FR": ("FR", data.read_json(data.split_paths("FR", "train")[1])[:40]),
          "EN": ("EN", data.read_json(data.DATA / "trial" / "EN" / "test.blind.json"))}
    a = tagger_ff.predict_spans(model, tok, st, scfg["taggers"]["xlmr"], device)
    dest = art_dir() / "scratch" / "smoke_tagger"
    tagger_ff.save(model, tok, info, dest)
    del model
    torch.cuda.empty_cache()
    try:
        m2, tok2, _ = tagger_ff.load(dest, device)
    except Exception as e:
        log(f"!!!!!! tagger gate: reload FAILED: {e}")
        return 14
    b = tagger_ff.predict_spans(m2, tok2, st, scfg["taggers"]["xlmr"], device)
    ag = tagger_ff.agreement(a, b)
    shutil.rmtree(dest, ignore_errors=True)
    _write(Path(root) / "smoke" / "tagger_reload.json", ag)
    log(f"tagger gate: save/reload agreement {ag}")
    if ag["n_common"] != len(a) or ag["max_prob_diff"] is None or ag["max_prob_diff"] > scfg.get("max_prob_diff", 0.05):
        return 15
    return 0


def gate_qwen(scfg, root, cand):
    """The c2 decode gate on the real path (FR/HE/KA, one full batch each at the real token budget, gold spans, real
    BERTScore + validator). Writes chosen/qwen7b.json."""
    return c2jobs.gate(scfg, root, FAMILY, cand)


# ------------------------------------------------------------------ inputs

def make_input(scfg, root, setname):
    d = set_dir(root, setname) / "input"
    if setname == "rehearsal":
        man = inputs.write_rehearsal(scfg["rehearsal"], d)
    else:
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        src, found = inputs.locate_test(scfg["test_input"], tok, art_dir() / "scratch" / "test_input", log=log)
        if not found:
            log("!!!!!! NO BLIND TEST FILE FOUND (sources " + ", ".join(scfg["test_input"].get("order", [])) +
                "): see docs/FF_TEST_DAY.md")
            return 7
        man = inputs.stage(found, d, src, expected=scfg.get("expected_langs", inputs.ALL15))
    log(f"input {setname}: source {man['source']}, folders "
        + ", ".join(f"{f}={v['lang']}:{v['n']}" for f, v in man["folders"].items())
        + (f"; MISSING expected {man['missing_expected']}" if man["missing_expected"] else "")
        + (f"; unexpected {man['unexpected']}" if man["unexpected"] else ""))
    if man["problems"]:
        log(f"!!!!!! input problems: {man['problems'][:10]}")
        return 7
    return 0


# ------------------------------------------------------------------ tagger fit, upload, fetch

def tag_fit(scfg, root):
    """Fit on all labelled data, predict the rehearsal spans in memory (fp32), save fp16 to $FF_ART_DIR/local."""
    import torch
    model, tok, info, rc = tagger_ff.fit(scfg, None, smoke=False, log=log)
    out = Path(root) / "tagger_fit"
    _write(out / "info.json", info)
    if rc:
        return rc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = inputs.staged(set_dir(root, "rehearsal") / "input")
    sp = tagger_ff.predict_spans(model, tok, st, scfg["taggers"]["xlmr"], device)
    tagger_ff.write_spans(out / "spans_inmem.json", sp)
    info["git_sha"] = git_sha()
    dest = tagger_ff.save(model, tok, info, art_dir() / "local" / prefix(scfg))
    log(f"tagger saved: {sorted(p.name for p in dest.iterdir())} "
        f"({sum(p.stat().st_size for p in dest.iterdir()) / 1e9:.2f} GB)")
    return 0


def upload(scfg, root):
    src = art_dir() / "local" / prefix(scfg)
    if not (src / tagger_ff.INFO).exists():
        log(f"!!!!!! nothing to upload in {src}")
        return 10
    info = json.loads((src / tagger_ff.INFO).read_text(encoding="utf-8"))
    fam = scfg["families"][FAMILY]
    extra = {"task": "semeval2027-task04-par-parseme", "round": scfg.get("round"), "git_sha": git_sha(),
             "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tagger_seed": info.get("seed"),
             "tagger_base": info.get("hf"), "tagger_base_revision": info.get("revision"),
             "labelled_sha256": info.get("labelled_sha256"), "n_labelled": info.get("n_labelled"),
             "inner_dev_f1": info.get("inner_dev_f1"), "best_epoch": info.get("best_epoch"),
             "generator": fam["candidates"][0], "arm": BAN_TAGGER}
    try:
        man = hub.upload_verified(scfg["hf_repo"], hub.token(), src, prefix(scfg), extra,
                                  art_dir() / "scratch" / "verify", log=log)
    except Exception as e:
        log(f"!!!!!! UPLOAD FAILED: {type(e).__name__}: {str(e)[:400]}")
        _write(Path(root) / "tagger_fit" / "upload.json", {"ok": False, "error": type(e).__name__})
        return 11
    _write(Path(root) / "tagger_fit" / "upload.json", {"ok": True, "repo": scfg["hf_repo"], "prefix": prefix(scfg),
                                                       "manifest": man})
    shutil.rmtree(art_dir() / "scratch" / "verify", ignore_errors=True)
    return 0


def fetch(scfg, root, setname):
    """Download the tagger from the private repo into $FF_ART_DIR/dl and verify it against its MANIFEST. Rehearsal:
    a failure fails the job (and the session). Test: a failure is recorded and the tag_refit job refits instead."""
    out = set_dir(root, setname) / "fetched.json"
    try:
        got, man = hub.fetch_verified(scfg["hf_repo"], hub.token(), prefix(scfg), art_dir() / "dl", log=log)
    except Exception as e:
        log(f"!!!!!! FETCH FAILED: {type(e).__name__}: {str(e)[:300]}")
        _write(out, {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"})
        return 11 if setname == "rehearsal" else 0
    if setname == "rehearsal":  # the downloaded manifest must be the one this session uploaded
        up = _read(Path(root) / "tagger_fit" / "upload.json") or {}
        if (up.get("manifest") or {}).get("files") != man["files"]:
            log("!!!!!! downloaded manifest differs from the uploaded one")
            _write(out, {"ok": False, "error": "manifest differs"})
            return 11
    _write(out, {"ok": True, "folder": str(got), "git_sha": man.get("git_sha"), "created_utc": man.get("created_utc"),
                 "labelled_sha256": man.get("labelled_sha256"), "files": len(man["files"])})
    log(f"fetched {scfg['hf_repo']}/{prefix(scfg)} (uploaded {man.get('created_utc')} from {man.get('git_sha')})")
    return 0


def tag_refit(scfg, root, setname):
    """Test-day fallback (PROTOCOL FF): only if the fetch failed, refit the tagger here with the same recipe/seed."""
    f = _read(set_dir(root, setname) / "fetched.json") or {}
    if f.get("ok"):
        log("tag_refit: not needed (the uploaded tagger was fetched and verified)")
        return 0
    log("!!!!!! FALLBACK: refitting the tagger at test time (fetch failed)")
    import torch
    model, tok, info, rc = tagger_ff.fit(scfg, None, smoke=False, log=log)
    _write(set_dir(root, setname) / "refit_info.json", info)
    if rc:
        return rc
    tagger_ff.save(model, tok, info, art_dir() / "refit" / prefix(scfg))
    del model
    torch.cuda.empty_cache()
    _write(set_dir(root, setname) / "refit.json", {"ok": True, "folder": str(art_dir() / "refit" / prefix(scfg))})
    return 0


def tagger_folder(scfg, root, setname):
    f = _read(set_dir(root, setname) / "fetched.json") or {}
    if f.get("ok"):
        return Path(f["folder"]), "hf"
    r = _read(set_dir(root, setname) / "refit.json") or {}
    if r.get("ok"):
        return Path(r["folder"]), "refit"
    return None, None


def spans_job(scfg, root, setname):
    import torch
    folder, source = tagger_folder(scfg, root, setname)
    if folder is None:
        log("!!!!!! no tagger available (fetch and refit both failed)")
        return 10
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model, tok, info = tagger_ff.load(folder, device)
    except Exception as e:
        log(f"!!!!!! tagger load check FAILED ({folder}): {e}")
        return 14
    st = inputs.staged(set_dir(root, setname) / "input")
    sp = tagger_ff.predict_spans(model, tok, st, scfg["taggers"]["xlmr"], device)
    tagger_ff.write_spans(set_dir(root, setname) / "spans.json", sp)
    stats = tagger_ff.span_stats(sp, st)
    rep = {"tagger_source": source, "tagger_folder": str(folder), "tagger_info": {k: info.get(k) for k in (
        "seed", "inner_dev_f1", "best_epoch", "labelled_sha256", "git_sha", "n_labelled")}, "stats": stats}
    if setname == "rehearsal":
        inmem = _read(Path(root) / "tagger_fit" / "spans_inmem_full.json")
        if inmem is None:
            log("!!!!!! no in-memory spans to compare")
            return 10
        rep["agreement_vs_inmem"] = tagger_ff.agreement(inmem, sp)
        log(f"span agreement downloaded-fp16 vs in-memory fp32: {rep['agreement_vs_inmem']}")
    _write(set_dir(root, setname) / "spans_report.json", rep)
    n = sum(v["n"] for v in stats.values())
    log(f"spans ({source}): {n} sentences, " + ", ".join(f"{f}:{v['n']}/{v['no_forms']} no-forms" for f, v in stats.items()))
    ag = rep.get("agreement_vs_inmem")
    if ag and (ag["n_common"] != ag["n_a"] or ag["rate"] < scfg.get("min_span_agreement", 0.95)):
        log("!!!!!! span agreement below the threshold")
        return 15
    return 0


# ------------------------------------------------------------------ decode

def assign_shards(counts, k):
    """{folder: shard}: greedy balance of n x LANG_COST over k shards (largest first, ties by name)."""
    load = [0.0] * k
    out = {}
    for folder, (lang, n) in sorted(counts.items(), key=lambda x: (-x[1][1] * LANG_COST.get(x[1][0], 1.0), x[0])):
        s = min(range(k), key=lambda i: (load[i], i))
        out[folder] = s
        load[s] += n * LANG_COST.get(lang, 1.0)
    return out


def session_langs(scfg):
    """Language codes this session decodes (None = all). configs/ff_test.json `session_langs` maps a Kaggle session
    number (env FF_SESSION, exported by run_kaggle.sh) to a subset, so the test can be split over two notebooks that
    run in parallel (sessions 3 + 4) when the queue is slow; `parpar ff package` merges their zips."""
    sl = (scfg.get("session_langs") or {}).get(str(os.environ.get("FF_SESSION", "")))
    return list(sl) if sl else None


def scoped(scfg, st):
    keep = session_langs(scfg)
    return st if keep is None else {f: v for f, v in st.items() if v[0] in keep}


def decode_cfg(scfg, spans_path, langs):
    fam = scfg["families"][FAMILY]
    over = {"id": scfg["id"], "cycle": "FF", "seed": 42, "langs": langs, "arms": [BAN_TAGGER],
            "gen_batch": fam.get("gen_batch", 8), **c2jobs.gen_budget(fam), "span_files": {BAN_TAGGER: str(spans_path)},
            "judge_enabled": False, "bt": {"enabled": False}, "calib": {"enabled": False}, "lid": ["lingua", "langid"]}
    return config.merge(config.DEFAULTS, over)


def decode(scfg, root, setname, shard):
    i, k = shard
    ch = c2jobs.read_chosen(root, FAMILY)
    if not ch:
        log("!!!!!! no chosen generator (gate did not pass)")
        return 9
    sd = set_dir(root, setname)
    if not (sd / "spans.json").exists():
        log("!!!!!! spans.json missing")
        return 10
    st = scoped(scfg, inputs.staged(sd / "input"))
    sh = assign_shards({f: (l, len(its)) for f, (l, its) in st.items()}, k)
    mine = [f for f in sorted(st) if sh[f] == i]
    todo = [f for f in mine if not common.done(sd / "pred" / f)]
    log(f"decode {setname} shard {i}/{k}: {mine} (todo {todo})")
    if not todo:
        return 0
    from ..c1.llm import Chat
    chat = Chat(ch["spec"])
    ok, note = chat.probe()
    log(f"generator {ch['spec']['hf']} rev {ch['spec'].get('revision')} probe ok={ok} {note} (load {chat.load_s:.0f}s)")
    if not ok:
        return 9
    cfg = decode_cfg(scfg, sd / "spans.json", sorted({st[f][0] for f in todo}))
    for f in todo:
        lang, items = st[f]
        with common.Timer() as t:
            preds, per = gen.run_simple(chat, cfg, BAN_TAGGER, lang, items, [], {})
        common.write_arm(sd / "pred" / f, items, preds,
                         {"model": ch["spec"]["hf"], "revision": ch["spec"].get("revision"), "arm": BAN_TAGGER,
                          "lang": lang, "folder": f, "n": len(items), "elapsed_s": t.s, "per_sentence": per})
        log(f"decoded {f} ({lang}): {len(items)} sentences in {t.s:.0f}s ({t.s / max(1, len(items)):.1f} s/sentence)")
    chat.unload()
    return 0


# ------------------------------------------------------------------ package, diagnostics, rehearsal score

def diagnostics(lang, items, preds, per):
    from ..c1 import stats
    n = max(1, len(items))
    srcs = [it["raw_text"] for it in items]
    pres = [bool(p.get("forms")) and idiom.present(x, p.get("forms") or [], lang) for x, p in zip(preds, per)]
    fl = [p.get("truncated") for p in per if p.get("truncated") is not None]
    return {"n": len(items), "copy_rate": sum(a.strip() == b.strip() for a, b in zip(preds, srcs)) / n,
            "garbage_rate": sum(stats.garbage(a, b) for a, b in zip(preds, srcs)) / n,
            "trunc_rate": sum(fl) / len(fl) if fl else None,
            "span_missing_rate": sum(1 for p in per if p.get("span_missing")) / n,
            "banned_form_left_rate": sum(pres) / n}


def _wrong_lang(lang, preds):
    try:
        from ..c1.langid import LangID
        li = LangID("lingua")
        return sum(li.wrong(p, lang) for p in preds) / max(1, len(preds)), li.backend
    except Exception as e:
        return None, f"unavailable ({type(e).__name__})"


def package(scfg, root, setname):
    sd = set_dir(root, setname)
    lay = submission.layout_of(scfg.get("submission"))
    st = scoped(scfg, inputs.staged(sd / "input"))
    preds, diag = {}, {}
    for f, (lang, items) in st.items():
        d = sd / "pred" / f
        if not common.done(d):
            continue
        p = [x["prediction"] for x in data.read_json(d / "test.system.json")]
        meta = data.read_json(d / "meta.json")
        preds[f] = p
        diag[f] = {"lang": lang, **diagnostics(lang, items, p, meta.get("per_sentence", [])),
                   "elapsed_s": meta.get("elapsed_s")}
        diag[f]["wrong_lang_lingua"], diag[f]["lid_backend"] = _wrong_lang(lang, p)
    z = sd / "submission" / lay["zip_name"]
    members = submission.write(preds, st, lay, z, files_dir=sd / "submission" / "files")
    expected = scfg.get("expected_langs", inputs.ALL15) if setname == "test" else sorted({l for l, _ in st.values()})
    if session_langs(scfg) is not None:  # a split session answers for its own languages only
        expected = [l for l in expected if l in session_langs(scfg)]
    errs, warns, info = submission.validate_zip(z, st, lay, expected_langs=expected, workdir=sd / "submission" / "orgval")
    missing = [f for f in st if f not in preds]
    rep = {"set": setname, "zip": str(z), "members": members, "errors": errs, "warnings": warns,
           "folders_without_prediction": missing, "expected_missing": [l for l in expected if l not in info["langs"]],
           "diagnostics": diag, "layout": lay, "git_sha": git_sha(),
           "spans": _read(sd / "spans_report.json"), "input": _read(sd / "input" / "input_manifest.json")}
    _write(sd / "report.json", rep)
    lines = [f"# FF {setname}: submission report", "", f"zip `{z.name}`: {len(members)} members; errors {len(errs)}; "
             f"warnings {len(warns)}; tagger source {(rep['spans'] or {}).get('tagger_source')}", "",
             "| folder | lang | n | copy | garbage | trunc | span missing | banned form left | wrong lang | s/sent |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for f, v in sorted(diag.items()):
        fmt = lambda x: "-" if x is None else f"{x:.3f}"
        lines.append(f"| {f} | {v['lang']} | {v['n']} | {fmt(v['copy_rate'])} | {fmt(v['garbage_rate'])} | "
                     f"{fmt(v['trunc_rate'])} | {fmt(v['span_missing_rate'])} | {fmt(v['banned_form_left_rate'])} | "
                     f"{fmt(v['wrong_lang_lingua'])} | {(v['elapsed_s'] or 0) / max(1, v['n']):.1f} |")
    lines += ["", "Errors: " + ("; ".join(errs) if errs else "none"), "Warnings: " + ("; ".join(warns) if warns else "none")]
    (sd / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines))
    if errs:
        log("!!!!!! SUBMISSION INVALID")
        return 6
    if missing or rep["expected_missing"]:
        log(f"!!!!!! PARTIAL: folders without prediction {missing}; expected languages missing {rep['expected_missing']}")
        return 8
    return 0


def rehearsal_score(scfg, root):
    """In-sample sanity score of the rehearsal (the tagger was trained on these sentences: NOT a result): the c1
    scorer on the 13 train-language folders (gated BERTScore + gate/copy/garbage/wrong-language/truncation) and the
    official scorer on the trial EN folder."""
    from ..c1 import evalphase
    sd = set_dir(root, "rehearsal")
    rc = scfg["rehearsal"]
    ch = c2jobs.read_chosen(root, FAMILY)
    spec = ch["spec"]
    out = sd / "eval"
    langs = [l for l in rc.get("langs", LANGS13) if common.done(sd / "pred" / l)]
    for l in langs:
        d = out / config.slug(spec["name"]) / BAN_TAGGER / l
        d.mkdir(parents=True, exist_ok=True)
        for name in ("test.system.json", "meta.json"):
            shutil.copyfile(sd / "pred" / l / name, d / name)
    cfg = config.merge(config.DEFAULTS, {"id": scfg["id"], "cycle": "FF", "seed": rc.get("seed", 42), "split": "train",
                                         "n_per_lang": rc.get("n_per_lang", 50), "langs": langs, "arms": [BAN_TAGGER],
                                         "models": [spec], "lid": ["lingua", "langid"], "judge_enabled": False,
                                         "bt": {"enabled": False}, "calib": {"enabled": False}})
    evalphase.score_phase(cfg, out)
    evalphase.report_phase(cfg, out)
    trial = {}
    for l in rc.get("trial_langs", ["EN"]):
        g = data.DATA / "trial" / l / "test.json"
        p = sd / "pred" / l / "test.system.json"
        if g.exists() and p.exists() and l not in langs:
            trial[l] = metrics.evaluate(g, p, l == "JA")
    _write(sd / "score_trial.json", trial)
    log(f"rehearsal (in-sample, NOT a result) trial: {trial}")
    return 0 if (out / "metrics.csv").exists() else 10
