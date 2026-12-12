"""Submission writer + validator (pure python; used in the Kaggle session AND locally by `parpar ff package`).

The zip layout is NOT published for Par-PARSEME 2027 (SUBMISSIONS.md: UNVERIFIED). Default = the PARSEME 2.0 layout
`submission.zip/<LANG>/test.system.json`, one folder per language, folder names as in the blind release. Everything
about the layout lives in the `submission` block of configs/ff_test.json (or a JSON file passed to
`parpar ff package --layout`), so adapting it on release day is a config edit, not a code change:
  path_template   member path inside the zip; placeholders {folder} {folder_lower} {lang} {lang_lower}
  zip_name        name of the zip file
  extra_files     {member path: text} written verbatim (e.g. a description file if the organizers ask for one)
  require_all     true: a missing expected language is an error (else a warning)
  org_validator   optional command run on every member file, e.g. ["python", "{tools}/validate.py", "{file}"]
                  ({tools} = the organizers' tools/ folder, {file} = the member file, {blind} = its blind file);
                  a non-zero exit is an error. Fill it in when the organizers publish a format checker."""
import json
import subprocess
import zipfile
from pathlib import Path

from .. import data

DEFAULT_LAYOUT = {"path_template": "{folder}/test.system.json", "zip_name": "submission.zip", "extra_files": {},
                  "require_all": False, "org_validator": None}
FORBIDDEN = ("__MACOSX/", ".DS_Store", "Thumbs.db")
FIXED_TIME = (2027, 1, 1, 0, 0, 0)


def layout_of(cfg=None):
    lay = dict(DEFAULT_LAYOUT)
    lay.update(cfg or {})
    return lay


def member(layout, folder, lang):
    return layout["path_template"].format(folder=folder, folder_lower=folder.lower(), lang=lang, lang_lower=lang.lower())


def predictions_file(blind, texts):
    """Official prediction list (same order as the blind file)."""
    assert len(blind) == len(texts), (len(blind), len(texts))
    return [{"source_sent_id": b["source_sent_id"], "prediction": t} for b, t in zip(blind, texts)]


def build_zip(files, zip_path):
    """files = {member path: bytes or str}. Deterministic zip: sorted members, fixed timestamps, no directory
    entries, nothing else. Written to a temp name then moved."""
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_name(zip_path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            body = files[name]
            zi = zipfile.ZipInfo(name, FIXED_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, body.encode("utf-8") if isinstance(body, str) else body)
    tmp.replace(zip_path)
    return zip_path


def write(preds_by_folder, blind_by_folder, layout, zip_path, files_dir=None):
    """preds_by_folder {folder: [prediction strings]}, blind_by_folder {folder: (lang, blind items)}.
    Writes the zip (and, if files_dir, the same files unzipped). Returns the member list."""
    files = {}
    for folder, texts in sorted(preds_by_folder.items()):
        lang, blind = blind_by_folder[folder]
        body = json.dumps(predictions_file(blind, texts), ensure_ascii=False, indent=2) + "\n"
        files[member(layout, folder, lang)] = body
    for name, text in (layout.get("extra_files") or {}).items():
        files[name] = text
    if files_dir:
        for name, body in files.items():
            p = Path(files_dir) / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
    build_zip(files, zip_path)
    return sorted(files)


def validate_zip(zip_path, blind_by_folder, layout, expected_langs=(), tools_dir=None, workdir=None):
    """(errors, warnings, info) for a submission zip against the blind files it answers.
    Checks: zip readable; no forbidden/extra members; one member per blind folder at the layout path; each member
    valid JSON, organizers' schema, same ids in the same order as its blind file, no empty prediction; expected
    languages present; optional organizers' validator per member."""
    errors, warnings = [], []
    info = {"members": [], "langs": [], "n": {}}
    try:
        z = zipfile.ZipFile(zip_path)
        names = z.namelist()
    except (OSError, zipfile.BadZipFile) as e:
        return [f"zip unreadable: {e}"], [], info
    info["members"] = names
    want = {member(layout, f, l): f for f, (l, _) in blind_by_folder.items()}
    extra_ok = set((layout.get("extra_files") or {}).keys())
    for n in names:
        if any(x in n for x in FORBIDDEN):
            errors.append(f"forbidden member {n}")
        elif n.endswith("/"):
            errors.append(f"directory entry {n} (members only)")
        elif n not in want and n not in extra_ok:
            errors.append(f"unexpected member {n}")
    if len(set(names)) != len(names):
        errors.append("duplicate members")
    present_langs = []
    for path, folder in sorted(want.items()):
        lang, blind = blind_by_folder[folder]
        if path not in names:
            continue
        try:
            pred = json.loads(z.read(path).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            errors.append(f"{path}: not valid UTF-8 JSON ({e})")
            continue
        errs = data.validate_predictions(pred, blind)
        errors += [f"{path}: {e}" for e in errs]
        if isinstance(pred, list) and pred and all(isinstance(p, dict) for p in pred):
            bad = [p.get("source_sent_id") for p in pred if not isinstance(p.get("prediction"), str)]
            if bad:
                errors.append(f"{path}: {len(bad)} non-string predictions")
            same = sum(1 for p, b in zip(pred, blind) if isinstance(p.get("prediction"), str)
                       and p["prediction"].strip() == b["raw_text"].strip())
            if same:
                warnings.append(f"{path}: {same}/{len(blind)} predictions are a copy of the source (gate 0)")
        info["n"][folder] = len(pred) if isinstance(pred, list) else 0
        present_langs.append(lang)
        if layout.get("org_validator"):
            errors += [f"{path}: organizers' validator: {e}" for e in
                       _org_validator(layout["org_validator"], z.read(path), path, blind, tools_dir, workdir)]
    info["langs"] = sorted(present_langs)
    missing_folders = [f for p, f in want.items() if p not in names]
    if missing_folders:
        warnings.append(f"blind folders without a prediction member: {sorted(missing_folders)}")
    miss = [l for l in expected_langs if l not in present_langs]
    if miss:
        (errors if layout.get("require_all") else warnings).append(f"expected languages missing: {miss}")
    return errors, warnings, info


def _org_validator(cmd, body, path, blind, tools_dir, workdir):
    import tempfile
    wd = Path(workdir or tempfile.mkdtemp(prefix="ff_orgval_"))
    f = wd / "member" / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(body)
    bf = f.with_name("blind_" + f.name)
    bf.write_text(json.dumps(blind, ensure_ascii=False), encoding="utf-8")
    argv = [a.format(file=str(f), blind=str(bf), tools=str(tools_dir or data.DATA / "tools")) for a in cmd]
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as e:
        return [f"could not run {argv[:3]}: {e}"]
    return [] if r.returncode == 0 else [f"exit {r.returncode}: {(r.stdout + r.stderr).strip()[-400:]}"]
