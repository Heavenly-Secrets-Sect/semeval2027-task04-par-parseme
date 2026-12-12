"""C2 session driver: runs the job list of plan.build on the two T4s, one process per job (own process group), with
the harness rules: no job starts if 1.3 x its estimated duration would cross HARD_STOP; at HARD_STOP or on SIGTERM
every running job group is killed and the results so far are zipped; a partial zip is rewritten atomically after every
job and every 10 minutes; one heartbeat line per job start/end.

Hugging Face: the parent downloads every model before the job that needs it (with HF_TOKEN if one was injected; the
token is removed from the environment at start-up and never given to a child). Jobs that load a gated model run with
HF_HUB_OFFLINE=1 from the cache. Gate jobs try their candidates in order (gated or failing -> next, logged loudly)."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..c1 import config
from . import assemble, harness, plan

REPO = Path(__file__).resolve().parents[3]
BIG = 4 * 1024 ** 3  # caches above this size are deleted when no pending job needs them (disk)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def n_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return sum(1 for l in out.splitlines() if l.startswith("GPU"))
    except Exception:
        return 0


SKIP_PATTERNS = ("onnx/", "openvino/", "original/", "metal/", "coreml/", ".onnx", ".msgpack", ".h5", ".ot", ".gguf",
                 ".tflite", ".mlmodel", ".pth")


def wanted_files(files):
    """Repo files to download: no alternative formats; a .bin/.pt weight file only when no .safetensors file sits in
    the same folder (LaBSE's 2_Dense, mDeBERTa may ship .bin only)."""
    st_dirs = {f.rsplit("/", 1)[0] if "/" in f else "" for f in files if f.endswith(".safetensors")}
    out = []
    for f in files:
        if any(x in f for x in SKIP_PATTERNS):
            continue
        d = f.rsplit("/", 1)[0] if "/" in f else ""
        if (f.endswith(".bin") or f.endswith(".pt")) and d in st_dirs:
            continue
        out.append(f)
    return out


class Driver:
    job_cmd = ("c2", "job")  # `python -m parpar <job_cmd> <argv>`; the FF driver uses ("ff", "job")

    common_models = plan.COMMON_MODELS  # shared resources prefetched before any job (fatal if not downloadable)

    def job_env(self, job, env):
        """Hook for subclasses (FF: HF_TOKEN for the jobs that upload to / download from the private repo)."""

    def build_jobs(self, scfg, smoke_only):
        return plan.build(scfg, smoke_only)

    def default_priors(self, scfg):
        return plan.priors(scfg)

    def __init__(self, scfg, cfg_path, root, work, partial, smoke_only=False):
        self.scfg, self.cfg_path, self.root, self.work = scfg, str(cfg_path), Path(root), Path(work)
        self.partial = Path(partial) if partial else None
        self.jobs = self.build_jobs(scfg, smoke_only)
        self.by_id = {j.id: j for j in self.jobs}
        self.state = {j.id: {"status": "pending", "cand": 0} for j in self.jobs}
        self.t0, self.budget, self.hard = harness.session_bounds()
        self.priors = harness.Priors(self.default_priors(scfg))
        self.token = os.environ.pop("HF_TOKEN", None) or os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
        self.ngpu = max(1, n_gpus())
        self.free = list(range(self.ngpu))
        self.running = {}
        self.fetched, self.gated, self.fetch_fail = set(), set(), {}
        self.stop, self.abort, self.graceful, self.last_zip = None, None, False, 0.0
        (self.root / "logs").mkdir(parents=True, exist_ok=True)
        (self.root / "session_config.json").write_text(json.dumps(scfg, indent=1), encoding="utf-8")

    # ------------------------------------------------------------ time
    def remaining(self):
        return self.hard - time.time()

    def hb(self, what, job, extra=""):
        log(f"[hb] {what} {job.id} ({job.kind}) elapsed {harness.fmt_h(time.time() - self.t0)} "
            f"remaining to HARD_STOP {harness.fmt_h(self.remaining())} {extra}")

    # ------------------------------------------------------------ downloads
    def prefetch(self, repo):
        if repo in self.fetched:
            return True
        if repo in self.fetch_fail:
            return False
        from huggingface_hub import HfApi, snapshot_download
        api = HfApi()
        last = None
        for attempt in range(3):
            try:
                info = api.model_info(repo, token=self.token)
                if getattr(info, "gated", False):
                    self.gated.add(repo)
                files = [s.rfilename for s in (info.siblings or [])]
                t = time.time()
                snapshot_download(repo, token=self.token, allow_patterns=wanted_files(files))
                log(f"[prefetch] {repo} ok ({time.time() - t:.0f}s){' GATED (token)' if repo in self.gated else ''}")
                self.fetched.add(repo)
                return True
            except Exception as e:  # gated without access, missing, network
                last = f"{type(e).__name__}: {str(e)[:300]}"
                if any(x in last for x in ("Gated", "401", "403", "RepositoryNotFound", "404")):
                    break
                time.sleep(20)
        self.fetch_fail[repo] = last
        log(f"[prefetch] !!!!!! {repo} FAILED: {last}")
        return False

    def drop_cache(self, repo):
        try:
            from huggingface_hub.constants import HF_HUB_CACHE
            d = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
            if d.exists() and sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) > BIG:
                shutil.rmtree(d, ignore_errors=True)
                self.fetched.discard(repo)
                log(f"[disk] removed cache of {repo}")
        except Exception as e:
            log(f"[disk] could not remove {repo}: {e}")

    def chosen_spec(self, gate_id):
        g = self.by_id.get(gate_id)
        if not g or not g.candidates:
            return None
        f = self.root / "chosen" / f"{g.gate}.json"
        return json.loads(f.read_text(encoding="utf-8"))["spec"] if f.exists() else None

    def job_specs(self, job):
        """Model specs a job may load: its current gate candidate and the chosen specs of the gates it requires."""
        sp = []
        if job.candidates:
            sp.append(job.candidates[self.state[job.id]["cand"]])
        for d in job.requires:
            c = self.chosen_spec(d)
            if c:
                sp.append(c)
        return sp

    def prefetch_kernels(self, repos):
        """Download every ref (main + v* branches) of the hub kernel repos a spec needs, while the parent is online,
        so the job finds whichever version transformers asks for in the cache. Returns False on any failure."""
        from huggingface_hub import HfApi, snapshot_download
        ok = True
        for repo in repos:
            if repo in self.fetched:
                continue
            try:
                refs = HfApi().list_repo_refs(repo)
                revs = ["main"] + [b.name for b in refs.branches if b.name != "main"]
                for r in revs:
                    snapshot_download(repo, revision=r)
                self.fetched.add(repo)
                log(f"[prefetch] kernel repo {repo} ok (refs {', '.join(revs)})")
            except Exception as e:
                ok = False
                self.fetch_fail[repo] = f"{type(e).__name__}: {str(e)[:300]}"
                log(f"[prefetch] !!!!!! kernel repo {repo} FAILED: {self.fetch_fail[repo]}")
        return ok

    def job_models(self, job):
        ms = list(job.models)
        if job.candidates:
            ms.append(job.candidates[self.state[job.id]["cand"]]["hf"])
        for d in job.requires:
            sp = self.chosen_spec(d)
            if sp:
                ms.append(sp["hf"])
        return ms

    # ------------------------------------------------------------ launching
    def deps(self, job):
        """'wait' | 'ready' | ('skip', reason)."""
        for d in job.requires:
            st = self.state[d]["status"]
            if st in ("pending", "running"):
                return "wait"
            if st != "ok":
                return ("skip", f"requires {d} ({st})")
        for d in job.after:
            if self.state[d]["status"] in ("pending", "running"):
                return "wait"
        return "ready"

    def launch(self, job, gpus):
        st = self.state[job.id]
        argv = list(job.argv)
        if job.candidates:
            argv += ["--cand", str(st["cand"])]
        cmd = [sys.executable, "-m", "parpar", *self.job_cmd, *argv, "--config", self.cfg_path, "--root", str(self.root)]
        env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        env.update(PYTHONPATH=str(REPO / "src"), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
                   CUDA_VISIBLE_DEVICES=",".join(str(g) for g in gpus) if gpus else "")
        if any(m in self.gated for m in self.job_models(job)):
            env["HF_HUB_OFFLINE"] = "1"
        if not any(sp.get("hub_kernels") for sp in self.job_specs(job)):
            env["USE_HUB_KERNELS"] = "0"  # hub kernels only where a spec requires them (gpt-oss MXFP4); c2-r3 fix
        self.job_env(job, env)
        lf = open(self.root / "logs" / f"{job.id}.log", "a", encoding="utf-8")
        p = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        self.running[job.id] = (p, time.time(), gpus, lf)
        st.update(status="running", started=time.time(), gpus=gpus, cmd=" ".join(argv))
        est = self.priors.est(job.kind)
        self.hb("START", job, f"est {est:.0f}s gpus {gpus or 'cpu'}{' cand ' + str(st['cand']) if job.candidates else ''}")

    def start_ready(self):
        started, reserved = 0, False
        for job in self.jobs:
            st = self.state[job.id]
            if st["status"] != "pending" or self.abort:
                continue
            d = self.deps(job)
            if d == "wait":
                continue
            if isinstance(d, tuple):
                st.update(status="skipped", reason=d[1])
                log(f"[skip] {job.id}: {d[1]}")
                continue
            est = self.priors.est(job.kind)
            if not harness.can_start(time.time(), est, self.hard):
                st.update(status="skipped_deadline", reason=f"est {est:.0f}s x1.3 > {self.remaining():.0f}s left")
                log(f"[skip] DEADLINE {job.id}: {st['reason']}")
                continue
            need = min(job.gpus, self.ngpu)
            if need and (reserved or len(self.free) < need):
                if need == 2 or job.gpus == 2:
                    reserved = True  # keep the GPUs for the higher-priority 2-GPU job
                continue
            models = self.job_models(job)
            ok = True
            for m in models:
                if not self.prefetch(m):
                    ok = False
                    break
            krepos = [r for sp in self.job_specs(job) for r in sp.get("kernel_repos", [])]
            if ok and krepos and not self.prefetch_kernels(krepos):
                ok = False
            if not ok:
                if job.candidates and st["cand"] + 1 < len(job.candidates):
                    log(f"[gate] !!!!!! {job.id}: candidate {st['cand']} ({job.candidates[st['cand']]['hf']}) not "
                        f"downloadable; FALLBACK to {job.candidates[st['cand'] + 1]['hf']}")
                    st["cand"] += 1
                    continue
                st.update(status="failed", reason=f"download failed: {models}")
                self.on_end(job, 1, 0.0)
                continue
            gpus = [self.free.pop(0) for _ in range(need)]
            self.launch(job, gpus)
            started += 1
        return started

    # ------------------------------------------------------------ finishing
    def reap(self):
        for jid in list(self.running):
            p, t, gpus, lf = self.running[jid]
            rc = p.poll()
            mx = self.by_id[jid].max_s
            if rc is None and mx and time.time() - t > mx:  # e.g. the gpt-oss gate: time-limited, then skipped cleanly
                log(f"!!!!!! {jid} exceeded its time limit ({mx:.0f}s): killed, counted as a failure")
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait(timeout=60)
                rc = p.returncode if p.returncode not in (None, 0) else -9
            if rc is None:
                continue
            lf.close()
            del self.running[jid]
            self.free = sorted(self.free + gpus)
            job = self.by_id[jid]
            dur = time.time() - t
            self.priors.add(job.kind, dur)
            st = self.state[jid]
            if rc != 0 and job.candidates and st["cand"] + 1 < len(job.candidates):
                bad = job.candidates[st["cand"]]["hf"]
                log(f"[gate] !!!!!! {jid}: candidate {st['cand']} ({bad}) FAILED rc={rc}; FALLBACK to "
                    f"{job.candidates[st['cand'] + 1]['hf']}")
                self.tail(jid)
                st["cand"] += 1
                st["status"] = "pending"
                if job.candidates[st["cand"]]["hf"] != bad:  # same repo with other load settings: keep the download
                    self.drop_cache(bad)
                self.hb("END", job, f"rc={rc} {dur:.0f}s (retry with next candidate)")
                continue
            st.update(status="ok" if rc == 0 else "failed", rc=rc, seconds=dur)
            self.on_end(job, rc, dur)

    def on_end(self, job, rc, dur):
        self.hb("END", job, f"rc={rc} {dur:.0f}s status {self.state[job.id]['status']}")
        if job.gate:  # one PASS/FAIL line per family of the session's self-smoke
            st = self.state[job.id]
            fb = bool(job.candidates) and st.get("cand", 0) > 0
            log(f"[selfsmoke] {'PASS' if rc == 0 else 'FAIL'} {job.gate}"
                + (f" ({job.candidates[st['cand']]['hf']})" if job.candidates else "")
                + (" FALLBACK (first candidate failed)" if fb else "") + ("" if rc == 0 or not job.optional
                                                                           else " (optional family)"))
        if rc != 0:
            self.tail(job.id)
            if job.gate and not job.optional:
                self.abort = f"required smoke gate {job.id} failed"
                log(f"!!!!!! ABORT: {self.abort}; no further job will start")
            elif job.id in self.scfg.get("stop_session_if_failed", []):  # e.g. s8: nothing useful left without gpt-oss
                self.abort, self.graceful = f"{job.id} failed and the session exists only for it", True
                log(f"!!!!!! STOP (exit 8, PARTIAL): {self.abort}")
        else:
            self.after_ok(job)
            if job.candidates and job.id in self.scfg.get("stop_session_if_fallback", []) \
                    and self.state[job.id]["cand"] > 0:  # e.g. s4: Aya unavailable, the fallback duplicates s1
                self.abort, self.graceful = f"{job.id} fell back to a model another session already runs", True
                log(f"!!!!!! STOP (exit 8, PARTIAL): {self.abort}")
        self.run_hook(job)
        self.cleanup()
        self.save()
        if job.kind == "score":
            self.summary(reps=500)
        self.zip_partial(force=True)  # after EVERY job (harness rule 2)

    def after_ok(self, job):
        """Measured smoke-gate speeds replace the duration priors of the real jobs."""
        try:
            if job.id == "gate_sft":
                ch = json.loads((self.root / "chosen" / "sft.json").read_text(encoding="utf-8"))
                sc = self.scfg["sft"]
                n_micro = 2550 / sc.get("micro_batch", 4) * sc.get("epochs", 1)
                est = n_micro * ch["s_per_micro"] * 1.1 + 900
                self.priors.defaults["sft"] = est
                log(f"[prior] sft job estimate from the smoke gate: {est:.0f}s ({ch['s_per_micro']:.2f}s/micro)")
            elif job.id.startswith("gate_") and job.gate in self.scfg.get("families", {}):
                ch = json.loads((self.root / "chosen" / f"{job.gate}.json").read_text(encoding="utf-8"))
                fc = dict(self.scfg["families"][job.gate])
                fc.setdefault("n_per_lang", self.scfg.get("n_per_lang", 25))
                est, per_batch = plan.decode_estimate(fc, ch)  # c2-r5: real gate languages/batches, no x1.5 with KA
                self.priors.defaults[f"dec:{job.gate}"] = est
                log(f"[prior] decode {job.gate} estimate from the smoke gate: {est:.0f}s per job ({per_batch:.0f}s per "
                    f"batch of {fc.get('gen_batch', 8)}, shards {plan.shard_langs(fc)})")
            elif job.id.startswith("gate_tagger_"):
                t = job.id[len("gate_tagger_"):]
                f = self.root / "tagger" / t / "seed42" / "smoke.json"
                sps = json.loads(f.read_text(encoding="utf-8"))["meta"]["s_per_step"]
                tc = self.scfg["taggers"][t]
                steps = 1150 / tc.get("batch", 16) * tc.get("epochs", 10)
                est = steps * sps * 1.25 + 240
                self.priors.defaults[f"tag:{t}"] = max(est, 180)
                log(f"[prior] tagger {t} job estimate from the smoke gate: {est:.0f}s ({sps:.3f}s/step)")
        except Exception as e:
            log(f"[prior] could not update from {job.id}: {e}")

    def run_hook(self, job):
        if not job.hook:
            return
        try:
            kind, *rest = job.hook.split(":")
            if kind == "tagger":
                t, s = rest[0], int(rest[1])
                if assemble.tagger(self.root, self.scfg, t, s):
                    log(f"[assemble] tagger {t} seed {s}: spans.json + spans_lex.json + span_eval.json written")
            elif kind == "sft":
                s = int(rest[0])
                sp = self.chosen_spec("gate_sft")
                if sp:
                    n = assemble.sft(self.root / "draws" / f"seed{s}", self.scfg, config.slug(sp["name"]),
                                     self.scfg["sft"].get("arms", ["sft_zs", "sft_ban_tagger"]), s)
                    if n:
                        log(f"[assemble] sft seed {s}: {n} (arm, language) cells written")
        except Exception as e:
            log(f"[assemble] !!!!!! hook {job.hook} failed: {type(e).__name__}: {e}")

    def cleanup(self):
        """Delete big model caches no pending or running job needs any more."""
        live = set()
        for j in self.jobs:
            if self.state[j.id]["status"] in ("pending", "running"):
                live.update(self.job_models(j))
                live.update(c["hf"] for c in j.candidates)
        for repo in list(self.fetched):
            if repo not in live and repo not in self.common_models:
                self.drop_cache(repo)

    def tail(self, jid, n=40):
        try:
            lines = (self.root / "logs" / f"{jid}.log").read_text(encoding="utf-8", errors="replace").splitlines()
            log(f"---- last {n} lines of {jid}.log ----\n" + "\n".join(lines[-n:]) + "\n---- end ----")
        except OSError:
            pass

    # ------------------------------------------------------------ results
    def save(self):
        out = {"session_t0": self.t0, "budget_hours": self.budget, "hard_stop": self.hard, "abort": self.abort,
               "priors": self.priors.to_json(), "gated": sorted(self.gated), "fetch_fail": self.fetch_fail,
               "jobs": {j.id: {**self.state[j.id], "kind": j.kind, "optional": j.optional} for j in self.jobs}}
        tmp = self.root / "jobs.json.tmp"
        tmp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, self.root / "jobs.json")

    def summary(self, reps=2000):
        try:
            from . import summary
            roots = [("this", self.root / "draws")]
            if (self.root / "org").exists():
                roots.append(("org", self.root / "org"))
            summary.write(roots, self.root / "summary", self.scfg, reps=reps, tagger_roots=[("this", self.root)])
        except Exception as e:
            log(f"[summary] !!!!!! failed: {type(e).__name__}: {e}")

    def zip_partial(self, force=False):
        if not self.partial or (not force and time.time() - self.last_zip < 60):
            return
        try:
            n = harness.zip_dir_atomic(self.work, self.partial)
            self.last_zip = time.time()
            log(f"[zip] partial zip {self.partial.name}: {n} files")
        except Exception as e:
            log(f"[zip] partial zip failed: {e}")

    def kill_all(self, why):
        for jid, (p, t, gpus, lf) in list(self.running.items()):
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.time() + 30
        while self.running and time.time() < deadline:
            for jid, (p, t, gpus, lf) in list(self.running.items()):
                if p.poll() is not None:
                    self._mark_killed(jid, why)
            time.sleep(1)
        for jid, (p, t, gpus, lf) in list(self.running.items()):
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait(timeout=30)
            self._mark_killed(jid, why)

    def _mark_killed(self, jid, why):
        p, t, gpus, lf = self.running.pop(jid)
        lf.close()
        self.free = sorted(self.free + gpus)
        self.priors.add(self.by_id[jid].kind, time.time() - t)
        self.state[jid].update(status=f"killed_{why}", seconds=time.time() - t)
        log(f"[kill] {jid} killed ({why})")

    # ------------------------------------------------------------ main loop
    def run(self):
        signal.signal(signal.SIGTERM, lambda *a: setattr(self, "stop", "term"))
        signal.signal(signal.SIGINT, lambda *a: setattr(self, "stop", "term"))
        log(f"[driver] {len(self.jobs)} jobs, {self.ngpu} GPU(s), HARD_STOP in {harness.fmt_h(self.remaining())}, "
            f"HF token {'present (parent only)' if self.token else 'absent'}")
        for m in self.common_models:  # shared resources: a failed download stops the session at once (c2-r1)
            if not self.prefetch(m):
                log(f"!!!!!! ABORT: shared model {m} could not be downloaded ({self.fetch_fail.get(m)}); "
                    f"no job started")
                self.abort = f"shared model {m} not downloadable"
                for j in self.jobs:
                    self.state[j.id].update(status="skipped", reason=self.abort)
                self.save()
                self.zip_partial(force=True)
                return 7
        while True:
            self.reap()
            if self.stop or time.time() >= self.hard:
                why = "term" if self.stop else "deadline"
                log(f"!!!!!! {'SIGTERM' if self.stop else 'HARD_STOP'} reached: killing {len(self.running)} running job(s)")
                self.kill_all(why)
                for j in self.jobs:
                    if self.state[j.id]["status"] == "pending":
                        self.state[j.id].update(status=f"skipped_{why}")
                break
            self.start_ready()
            pend = [j for j in self.jobs if self.state[j.id]["status"] == "pending"]
            if not self.running and (not pend or self.abort):
                for j in pend:
                    self.state[j.id].update(status="skipped", reason=self.abort or "unreachable")
                break
            if not self.running and pend and all(self.deps(j) == "wait" for j in pend):
                log("!!!!!! dependency deadlock; stopping")
                break
            if time.time() - self.last_zip > 600:
                self.zip_partial(force=True)
            time.sleep(5)
        self.save()
        self.summary(reps=2000)
        self.save()
        self.zip_partial(force=True)
        return self.exit_code()

    def exit_code(self):
        sts = {j.id: self.state[j.id]["status"] for j in self.jobs}
        log("[driver] final job states:\n" + "\n".join(f"  {k}: {v}" + (f" ({self.state[k].get('reason')})"
                                                                        if self.state[k].get("reason") else "")
                                                       for k, v in sts.items()))
        if self.stop:
            return 143
        if self.abort and not self.graceful:
            return 7
        # a job still pending/running here never ran (dependency deadlock, early break): a failure, never 'done'
        left = [k for k, v in sts.items() if v in ("pending", "running")]
        if left:
            log(f"!!!!!! FAILED: {len(left)} job(s) never ran: {', '.join(left[:12])}")
            return 6
        # a budget stop (skipped/killed at HARD_STOP) is not a failure: exit 0, flagged loudly below (C1c rule)
        if any(st == "failed" for jid, st in sts.items() if not self.by_id[jid].optional):
            return 6
        # the session's reason to exist is gone (Aya fell back, gpt-oss gate failed) or an optional row is missing:
        # exit 8 = PARTIAL, never 'done' (checker review of c2-r2)
        opt_failed = [k for k, v in sts.items() if self.by_id[k].optional and v == "failed"]
        if self.graceful or opt_failed:
            log(f"!!!!!! PARTIAL (exit 8): {self.abort or ''} optional jobs failed: {', '.join(opt_failed[:20]) or '-'}; "
                f"skipped: {', '.join(k for k, v in sts.items() if v == 'skipped')[:600]}")
            return 8
        # c2-r5: jobs the session exists for (config `must_run`, id prefixes, e.g. the gpt-oss decode shards) that did
        # not end ok (skipped by the deadline rule included, as in c2-r4) make the session PARTIAL, never 'done'
        must = [k for k, v in sts.items() if v != "ok"
                and any(k.startswith(p) for p in self.scfg.get("must_run", []))]
        if must:
            log(f"!!!!!! PARTIAL (exit 8): required work not done: "
                + ", ".join(f"{k} ({sts[k]}{': ' + str(self.state[k].get('reason')) if self.state[k].get('reason') else ''})"
                            for k in must[:12]))
            return 8
        dl = [k for k, v in sts.items() if "deadline" in v]
        if dl:
            log(f"!!!!!! DEADLINE: {len(dl)} job(s) not run or killed by the time budget: {', '.join(dl[:12])}")
        opt = [k for k, v in sts.items() if self.by_id[k].optional and v not in ("ok",)]
        if opt:
            log(f"!!!!!! optional jobs not ok (session still exits 0): {', '.join(opt[:20])}")
        return 0
