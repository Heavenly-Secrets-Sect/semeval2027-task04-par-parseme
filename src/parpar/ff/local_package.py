"""Local packaging + validation of FF predictions (Mac; no model, no download): read one or more FF session result
zips (or extracted folders), merge the per-language prediction files, check them against the blind files, write the
submission zip in the configured layout and validate it.

  PYTHONPATH=src .venv/bin/python -m parpar ff package --from runs_inbox/<repo>/<tag>/<...>/ff_test_s2.zip \
      [--from <second session zip>] [--set test] [--blind-dir data/task-repo/par-parseme] \
      [--layout configs/ff_test.json] [--out outputs/ff/submission.zip]

Blind files: from --blind-dir when given (e.g. the GitLab clone after the release; folders must match), else the
copies the session staged (ff/<set>/input/). Exit 0 valid, 1 errors, 2 nothing found, 3 languages missing."""
import io
import json
import re
import zipfile
from pathlib import Path

from .. import data
from . import inputs, submission

PRED_RE = re.compile(r"(?:^|/)ff/(rehearsal|test)/pred/([^/]+)/test\.system\.json$")
BLIND_RE = re.compile(r"(?:^|/)ff/(rehearsal|test)/input/([^/]+)/test\.blind\.json$")


def _members(src):
    """{relative path: bytes loader} of a result zip or a folder."""
    src = Path(src)
    if src.is_dir():
        return {str(p.relative_to(src)).replace("\\", "/"): (lambda p=p: p.read_bytes())
                for p in src.rglob("*") if p.is_file()}
    z = zipfile.ZipFile(src)
    out = {}
    for n in z.namelist():
        out[n] = (lambda n=n: z.read(n))
        if n.endswith(".zip") and "/submission/" not in n:  # a session zip inside a fetched bundle
            inner = zipfile.ZipFile(io.BytesIO(z.read(n)))
            for m in inner.namelist():
                out[f"{n}!/{m}"] = (lambda m=m, inner=inner: inner.read(m))
    return out


def collect(sources, setname="test", log=print):
    """(preds {folder: [str]}, blind {folder: (lang, items)}, origin {folder: source}) merged over sources in order
    (the first source holding a folder wins; later duplicates are reported, never mixed)."""
    preds, blind, origin = {}, {}, {}
    for src in sources:
        mem = _members(src)
        for name, load in sorted(mem.items()):
            m = PRED_RE.search(name)
            if m and m.group(1) == setname:
                folder = m.group(2)
                if folder in preds:
                    log(f"[package] {folder}: also in {src}:{name}; keeping {origin[folder]}")
                    continue
                preds[folder] = json.loads(load().decode("utf-8"))  # [{source_sent_id, prediction}]
                origin[folder] = f"{src}:{name}"
            m = BLIND_RE.search(name)
            if m and m.group(1) == setname and m.group(2) not in blind:
                blind[m.group(2)] = (inputs.lang_code(m.group(2)), json.loads(load().decode("utf-8")))
    return preds, blind, origin


def run(sources, setname="test", blind_dir=None, layout=None, out=None, expected=None, log=print):
    preds, blind, origin = collect(sources, setname, log)
    if not preds:
        log(f"[package] no ff/{setname}/pred/<FOLDER>/test.system.json in {sources}")
        return 2
    if blind_dir:
        ext = {f: (inputs.lang_code(f), data.read_json(p)) for f, p in inputs.find_blind_files(blind_dir).items()}
        for f, (l, its) in ext.items():
            if f in blind and [x["source_sent_id"] for x in its] != [x["source_sent_id"] for x in blind[f][1]]:
                log(f"[package] !!!!!! {f}: the blind file in {blind_dir} differs from the session's copy (ids/order)")
        blind = {**blind, **ext}  # the release files are authoritative where both exist
    lay = submission.layout_of(layout)
    missing_blind = sorted(set(preds) - set(blind))
    if missing_blind:
        log(f"[package] !!!!!! predictions without a blind file: {missing_blind} (not packaged)")
    use, bad = {}, {}
    for f, rows in preds.items():  # align BY ID to the blind file (never by position)
        if f not in blind:
            continue
        by_id = {r.get("source_sent_id"): r.get("prediction") for r in rows if isinstance(r, dict)}
        want = [b["source_sent_id"] for b in blind[f][1]]
        miss = [i for i in want if i not in by_id]
        extra = len(set(by_id) - set(want))
        if miss or extra or len(rows) != len(want):
            bad[f] = {"missing_ids": len(miss), "extra_ids": extra, "rows": len(rows), "blind": len(want)}
            continue
        use[f] = [by_id[i] for i in want]
    if bad:
        log(f"[package] !!!!!! predictions do not match the blind ids: {bad}")
        return 1
    out = Path(out or Path("outputs/ff") / lay["zip_name"])
    members = submission.write(use, blind, lay, out)
    exp = expected if expected is not None else inputs.ALL15
    errs, warns, info = submission.validate_zip(out, {f: blind[f] for f in blind}, lay, expected_langs=exp)
    log(f"[package] wrote {out} ({out.stat().st_size} bytes)")
    for mname in members:
        log(f"   {mname}")
    for f in sorted(use):
        log(f"[package] {f} ({blind[f][0]}): {len(use[f])} predictions from {origin[f]}")
    for w in warns:
        log(f"[package] WARNING {w}")
    for e in errs:
        log(f"[package] ERROR {e}")
    if errs:
        return 1
    miss = [l for l in exp if l not in info["langs"]]
    if miss:
        log(f"[package] !!!!!! languages missing from the submission: {miss}")
        return 3
    log("[package] VALID")
    return 0
