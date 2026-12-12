"""python -m parpar {validate,eval,run}"""
import argparse
import csv
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

from . import data
from .data import REPO


def _git_sha():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def cmd_validate(a):
    blind = data.read_json(a.blind) if a.blind else None
    errors = data.validate_predictions(data.read_json(a.pred), blind)
    print("\n".join(errors) if errors else "OK")
    return 1 if errors else 0


def cmd_eval(a):
    from . import metrics
    print(json.dumps(metrics.evaluate(a.gold, a.pred, a.lang == "JA"), indent=2))
    return 0


_usable = data.usable


def cmd_run(a):
    from . import generate, metrics
    system = generate.copy_baseline if a.system == "copy" else generate.LLM(a.model)
    out_root, results = Path(a.out), {}
    for lang in a.langs:
        gold_path, _ = data.split_paths(lang, a.split)
        gold = data.sample(_usable(data.read_json(gold_path)), a.n, a.seed)
        blind = data.to_blind(gold)
        pred_path = out_root / lang / "test.system.json"
        if not (a.resume and pred_path.exists()):  # resume-safe: reuse finished languages
            data.write_predictions(pred_path, blind, system(blind, lang))
        errors = data.validate_predictions(data.read_json(pred_path), blind)
        if errors:
            raise SystemExit(f"{lang}: invalid output: {errors}")
        gold_sub = out_root / lang / "gold_subset.json"  # evaluate.py needs gold aligned with the subset
        data.write_json(gold_sub, gold)
        results[lang] = metrics.evaluate(gold_sub, pred_path, lang == "JA")
        results[lang]["gold_sha"] = hashlib.sha256(gold_sub.read_bytes()).hexdigest()[:10]
        print(lang, results[lang], flush=True)
    macro = sum(r["bertscore"] for r in results.values()) / len(results)
    summary = {"system": a.system, "model": a.model if a.system == "llm" else None, "split": a.split,
               "n_per_lang": a.n, "seed": a.seed, "sha": _git_sha(), "macro_bertscore": macro, "langs": results}
    data.write_json(out_root / "scores.json", summary)
    print(f"macro BERTScore over {len(results)} langs: {macro:.2f}")
    if a.log_runs:
        new = not Path(a.log_runs).exists()
        with open(a.log_runs, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow("run_id,date,commit,cycle,variant,seed,split,fold,metric,value,gpu_hours,notes,data_hash".split(","))
            variant = a.system if a.system == "copy" else a.model.split("/")[-1]
            for lang, r in results.items():
                w.writerow([f"{a.cycle}-{variant}-{lang}-n{a.n}", datetime.date.today(), summary["sha"], a.cycle,
                            variant, a.seed, f"{a.split}-sample", "", "gated_bertscore", f"{r['bertscore']:.2f}",
                            0, f"n={r['n']} gate0={r['n_gate_zero']} entropy={r['entropy']:.3f} variety={r['variety']:.0f}",
                            r["gold_sha"]])
    return 0


def cmd_c1(a):
    from .c1 import config, evalphase, gen
    cfg = config.load(a.config, json.loads(a.set) if a.set else None)
    shard = tuple(int(x) for x in a.shard.split("/"))
    phases = ["generate", "score", "judge", "report"] if a.phase == "all" else [a.phase]
    for ph in phases:
        print(f"== c1 {ph} (arms: {', '.join(cfg['arms'])}; langs: {len(cfg['langs'])} x {cfg['n_per_lang']})", flush=True)
        if ph == "generate":
            gen.generate_phase(cfg, a.out, shard)
        elif ph == "score":
            evalphase.score_phase(cfg, a.out)
        elif ph == "judge":
            evalphase.judge_phase(cfg, a.out, shard)
        else:
            evalphase.report_phase(cfg, a.out, a.log_runs)
    return 0


def cmd_c1b(a):
    from .c1 import config
    from .c1b import driver, summary
    if a.action == "summary":
        res = summary.write(a.root, a.out, a.model, a.reps)
        print(summary.to_markdown(res))
        return 0 if "error" not in res else 1
    cfg = config.load(a.config, json.loads(a.set) if a.set else None)
    if a.action == "n-candidates":
        print(len(driver.candidates(cfg)))
    elif a.action == "override":
        print(json.dumps(driver.override(cfg, a.idx, a.seed, a.shard_by, json.loads(a.extra) if a.extra else None)))
    elif a.action == "hf-id":
        print(driver.candidates(cfg)[a.idx]["hf"])
    elif a.action == "smoke-check":
        probs = driver.smoke_check(cfg, a.out)
        print("\n".join(probs) if probs else "SMOKE OK")
        return 1 if probs else 0
    return 0


def cmd_c1c(a):
    from .c1 import config
    from .c1c import driver, mp, summary
    cfg = config.load(a.config, json.loads(a.set) if a.set else None)
    seeds = [int(x) for x in a.seeds.split()] if a.seeds else [a.seed]
    if a.action == "override":
        print(json.dumps(driver.override(cfg, a.seed, json.loads(a.extra) if a.extra else None)))
    elif a.action == "thresholds":  # meaning-filter threshold per language, chosen on TRAIN only; cached in mp.threshold_file
        emb, name = mp.load_embedder(cfg)
        t = mp.get_thresholds(cfg, emb, name)
        print(f"[mp] embedder {name}; tau per language: " + " ".join(f"{l}={t[l]['tau']:.3f}" for l in cfg["langs"]))
        print(json.dumps({l: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t[l].items()} for l in cfg["langs"]}))
    elif a.action == "smoke-check":
        probs = driver.smoke_check(cfg, a.out)
        print("\n".join(probs) if probs else "SMOKE OK")
        return 1 if probs else 0
    elif a.action == "check":
        comp = driver.completeness(a.root, cfg, seeds, stage=a.stage)
        for sd, c in comp.items():
            print(f"seed {sd}: {c['status']} ({c['n_found']}/{c['n_expected']})"
                  + (f" missing {', '.join(c['missing'][:8])}" if c["missing"] else ""))
        if any(c["status"] == "incomplete" for c in comp.values()):
            return 6
        return 8 if any(c["status"] == "not_started" for c in comp.values()) else 0
    elif a.action == "summary":
        res = summary.write(a.root, cfg, seeds, a.out, a.reps)
        print(summary.to_markdown(res))
    return 0


def cmd_c2(a):
    """C2 cycle: `run` = session driver (Kaggle), `job` = one job (launched by the driver), `summary`, `plan`."""
    from .c2 import plan
    if a.action == "plan":
        scfg = plan.load(a.config)
        probs = plan.validate(scfg)
        for j in plan.build(scfg, a.smoke_only):
            print(f"{j.id:28s} {j.kind:18s} gpus={j.gpus} requires={','.join(j.requires) or '-'} "
                  f"after={len(j.after)} optional={j.optional}")
        print(f"planned wall hours (priors, 2 GPUs, + 0.25 h setup): {plan.est_hours(scfg):.2f}")
        print("\n".join(probs) if probs else "config OK")
        return 1 if probs else 0
    if a.action == "summary":
        from .c2 import summary
        roots = [tuple(r.split("=", 1)) for r in a.roots]
        troots = [tuple(r.split("=", 1)) for r in (a.tagger_roots or [])]
        pairs = [tuple(p.split(",", 1)) for p in (a.pair or [])]
        res = summary.write(roots, a.out, None, a.reps, troots, a.control, pairs)
        print(summary.to_markdown(res))
        return 0
    if a.action == "run":
        from .c2 import driver
        scfg = plan.load(a.config)
        probs = plan.validate(scfg)
        if probs:
            print("config problems:\n" + "\n".join(probs), flush=True)
            return 3
        return driver.Driver(scfg, a.config, a.root, a.work, a.partial, a.smoke_only).run()
    # ---- job ----
    scfg = plan.load(a.config)
    name = a.job
    if name == "tagger":
        from .c2 import tagger
        return tagger.run(scfg, a.tagger, a.seed, a.fold, a.root, a.smoke)
    if name == "sft-gate":
        from .c2 import sft
        spec = scfg["sft"]["candidates"][a.cand]
        rc = sft.run(scfg, 42, 0, a.root, spec, smoke=True)
        if rc == 0:
            from .c1.config import slug
            m = json.loads((Path(a.root) / "sft" / slug(spec["name"]) / "seed42" / "smoke.json")
                           .read_text(encoding="utf-8"))["train"]
            f = Path(a.root) / "chosen" / "sft.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"family": "sft", "cand": a.cand, "spec": spec, "fallback": a.cand > 0,
                                     "s_per_micro": m["s_per_micro"], "smoke_train": m}, indent=1), encoding="utf-8")
            if a.cand > 0:
                print(f"[gate] !!!!!! FALLBACK for sft: using {spec['hf']}", flush=True)
        return rc
    if name == "sft":
        from .c2 import jobs, sft
        ch = jobs.read_chosen(a.root, "sft")
        if not ch:
            print("no chosen SFT model (gate did not pass)", flush=True)
            return 9
        return sft.run(scfg, a.seed, a.fold, a.root, ch["spec"])
    from .c2 import jobs
    if name == "gate":
        return jobs.gate(scfg, a.root, a.family, a.cand)
    if name == "decode":
        return jobs.decode(scfg, a.root, a.family, a.draw, tuple(int(x) for x in a.shard.split("/")))
    if name == "score":
        return jobs.score(scfg, a.root, a.draw)
    if name == "mp":
        return jobs.mp_thresholds(scfg, a.root)
    if name == "rescore":
        return jobs.rescore_org(scfg, a.root)
    if name == "scorer-gate":
        return jobs.scorer_gate(scfg, a.root)
    print(f"unknown job {name}")
    return 2


def cmd_ff(a):
    """FF final fit: `run` = session driver (Kaggle), `job` = one job, `plan`, `package` = local packaging/validation."""
    from .ff import plan_ff
    if a.action == "package":
        from .ff import local_package
        lay = None
        if a.layout:
            j = json.loads(Path(a.layout).read_text(encoding="utf-8"))
            lay = j.get("submission", j)
        exp = a.expected.split(",") if a.expected else None
        return local_package.run(a.sources or [], a.set or "test", a.blind_dir, lay, a.out, exp)
    scfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if a.action == "plan":
        probs = plan_ff.validate(scfg)
        for j in plan_ff.build(scfg, a.smoke_only):
            print(f"{j.id:14s} {j.kind:12s} gpus={j.gpus} token={j.token} requires={','.join(j.requires) or '-'} "
                  f"after={','.join(j.after) or '-'}")
        print(f"planned wall hours (priors, 2 GPUs, + 0.3 h setup): {plan_ff.est_hours(scfg):.2f}")
        print("\n".join(probs) if probs else "config OK")
        return 1 if probs else 0
    if a.action == "run":
        from .ff import driver_ff
        probs = plan_ff.validate(scfg)
        if probs:
            print("config problems:\n" + "\n".join(probs), flush=True)
            return 3
        return driver_ff.FFDriver(scfg, a.config, a.root, a.work, a.partial, a.smoke_only).run()
    from .c2 import jobs as c2jobs
    from .ff import jobs_ff as J
    s = a.set or ("rehearsal" if scfg["mode"] == "fit" else "test")
    table = {
        "scorer-gate": lambda: c2jobs.scorer_gate(scfg, a.root),
        "gate-writer": lambda: J.gate_writer(scfg, a.root),
        "gate-hub": lambda: J.gate_hub(scfg, a.root),
        "gate-tagger": lambda: J.gate_tagger(scfg, a.root),
        "gate-qwen": lambda: J.gate_qwen(scfg, a.root, a.cand),
        "input": lambda: J.make_input(scfg, a.root, s),
        "tag-fit": lambda: J.tag_fit(scfg, a.root),
        "upload": lambda: J.upload(scfg, a.root),
        "fetch": lambda: J.fetch(scfg, a.root, s),
        "tag-refit": lambda: J.tag_refit(scfg, a.root, s),
        "spans": lambda: J.spans_job(scfg, a.root, s),
        "decode": lambda: J.decode(scfg, a.root, s, tuple(int(x) for x in a.shard.split("/"))),
        "package": lambda: J.package(scfg, a.root, s),
        "rehearsal-score": lambda: J.rehearsal_score(scfg, a.root),
    }
    if a.job not in table:
        print(f"unknown job {a.job}; known: {', '.join(table)}")
        return 2
    return table[a.job]()


def main(argv=None):
    p = argparse.ArgumentParser(prog="parpar")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate"); v.add_argument("pred"); v.add_argument("--blind"); v.set_defaults(f=cmd_validate)
    e = sub.add_parser("eval"); e.add_argument("gold"); e.add_argument("pred"); e.add_argument("--lang", default="")
    e.set_defaults(f=cmd_eval)
    r = sub.add_parser("run", help="generate + validate + score on a labelled split")
    r.add_argument("--system", choices=["copy", "llm"], default="copy")
    r.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    r.add_argument("--langs", nargs="+", default=["FR", "PL", "JA"])
    r.add_argument("--split", choices=["train", "trial"], default="train")
    r.add_argument("-n", type=int, default=10, help="sentences per language (0 = all)")
    r.add_argument("--seed", type=int, default=42, help="seed of the sentence sample")
    r.add_argument("--out", default="outputs/run")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--log-runs", help="append one row per language to this runs.csv")
    r.add_argument("--cycle", default="C0")
    r.set_defaults(f=cmd_run)
    c = sub.add_parser("c1", help="C1 bake-off: few-shot + hard ban + generate-N rerank")
    c.add_argument("phase", choices=["generate", "score", "judge", "report", "all"])
    c.add_argument("--config", default="configs/c1_fewshot_ban_rerank.json")
    c.add_argument("--out", default="outputs/c1")
    c.add_argument("--shard", default="0/1", help="i/k: this process takes models (or judges) with index %% k == i")
    c.add_argument("--set", help="JSON dict merged over the config, e.g. '{\"n_per_lang\": 5}'")
    c.add_argument("--log-runs", help="append the macro rows to this runs.csv (report phase)")
    c.set_defaults(f=cmd_c1)
    b = sub.add_parser("c1b", help="C1b night stage helpers (candidates, overrides, smoke check, summary)")
    b.add_argument("action", choices=["n-candidates", "override", "hf-id", "smoke-check", "summary"])
    b.add_argument("--extra", help="JSON dict added to the override")
    b.add_argument("--config", default="configs/c1b_qwen25.json")
    b.add_argument("--set"); b.add_argument("--out", default="outputs/c1b"); b.add_argument("--root", default="outputs/c1b")
    b.add_argument("--idx", type=int, default=0); b.add_argument("--seed", type=int, default=42)
    b.add_argument("--shard-by", default="lang", dest="shard_by"); b.add_argument("--model")
    b.add_argument("--reps", type=int, default=2000)
    b.set_defaults(f=cmd_c1b)
    c3 = sub.add_parser("c1c", help="C1c night stage helpers (override, thresholds, smoke check, completeness, summary)")
    c3.add_argument("action", choices=["override", "thresholds", "smoke-check", "check", "summary"])
    c3.add_argument("--config", default="configs/c1c_s1.json")
    c3.add_argument("--set"); c3.add_argument("--extra")
    c3.add_argument("--out", default="outputs/c1c"); c3.add_argument("--root", default="outputs/c1c")
    c3.add_argument("--seed", type=int, default=42); c3.add_argument("--seeds", help="space-separated seeds")
    c3.add_argument("--reps", type=int, default=2000)
    c3.add_argument("--stage", choices=["gen", "score"], default="score", help="check: gen = generation files only (retry loop), score = scored cells (final decision)")
    c3.set_defaults(f=cmd_c1c)
    c2 = sub.add_parser("c2", help="C2 cycle: idiom tagger + ban, oracle, QLoRA-SFT, other generators (driver, jobs, summary)")
    c2.add_argument("action", choices=["run", "job", "summary", "plan"])
    c2.add_argument("job", nargs="?", help="job name (action job): tagger, sft, sft-gate, gate, decode, score, mp, rescore")
    c2.add_argument("--config", default="configs/c2_s1.json")
    c2.add_argument("--root", default="outputs/c2")
    c2.add_argument("--work", default="outputs", help="run: folder zipped into the partial zip")
    c2.add_argument("--partial", help="run: path of the partial zip (rewritten atomically after every job)")
    c2.add_argument("--smoke-only", action="store_true", dest="smoke_only")
    c2.add_argument("--tagger", default="xlmr"); c2.add_argument("--seed", type=int, default=42)
    c2.add_argument("--fold", type=int, default=0); c2.add_argument("--smoke", action="store_true")
    c2.add_argument("--cand", type=int, default=0); c2.add_argument("--family"); c2.add_argument("--draw", type=int, default=42)
    c2.add_argument("--shard", default="0/1")
    c2.add_argument("--roots", nargs="*", default=[], help="summary: label=path of a folder holding seed<S>/ (one per session)")
    c2.add_argument("--tagger-roots", nargs="*", dest="tagger_roots", help="summary: label=path of a session root (tagger/)")
    c2.add_argument("--control", help="summary: label:model:arm of the control")
    c2.add_argument("--pair", action="append", help="summary: extra comparison 'a,b' (systems label:model:arm)")
    c2.add_argument("--out", default="outputs/c2_summary"); c2.add_argument("--reps", type=int, default=2000)
    c2.set_defaults(f=cmd_c2)
    ff = sub.add_parser("ff", help="FF final fit: tagger on all labelled data -> private HF repo; test-time decode; package")
    ff.add_argument("action", choices=["run", "job", "plan", "package"])
    ff.add_argument("job", nargs="?", help="job name (action job)")
    ff.add_argument("--config", default="configs/ff_fit.json")
    ff.add_argument("--root", default="outputs/ff")
    ff.add_argument("--work", default="outputs", help="run: folder zipped into the partial zip")
    ff.add_argument("--partial", help="run: path of the partial zip")
    ff.add_argument("--smoke-only", action="store_true", dest="smoke_only")
    ff.add_argument("--set", choices=["rehearsal", "test"]); ff.add_argument("--shard", default="0/1")
    ff.add_argument("--cand", type=int, default=0)
    ff.add_argument("--from", dest="sources", action="append", help="package: session result zip or folder (repeat)")
    ff.add_argument("--blind-dir", dest="blind_dir", help="package: folder with <LANG>/test.blind.json")
    ff.add_argument("--layout", help="package: JSON with a `submission` block (default: built-in PARSEME layout)")
    ff.add_argument("--out", help="package: output zip path")
    ff.add_argument("--expected", help="package: comma-separated expected language codes (default: the 15)")
    ff.set_defaults(f=cmd_ff)
    a = p.parse_args(argv)
    return a.f(a)
