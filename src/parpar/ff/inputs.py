"""FF inputs (pure python except the optional HF dataset download): the labelled data the final tagger is fitted on,
the rehearsal input set, and the blind test files on release day.

Release-day layout (task page, verified 2026-12-09): one folder per language with `test.blind.json` = list of
{source_sent_id, raw_text}. Folder names are kept as given for the submission; the language code used for prompts,
spans and the ban is derived from the folder name (`lang_code`). Sources, tried in the order of
`test_input.order` in configs/ff_test.json (first one that holds at least one blind file wins):
  env     FF_TEST_DIR=<dir with <LANG>/test.blind.json>   (manual runs only; the bot cannot set it)
  hf      private HF dataset `test_input.hf_dataset` (owner uploads <LANG>/test.blind.json there by hand)
  gitlab  the fresh clone of gitlab.com/parseme/sharedtask-data made by run_kaggle.sh (par-parseme/<LANG>/)"""
import hashlib
import json
import os
import shutil
from pathlib import Path

from .. import data
from ..c1.config import LANGS13

ALL15 = LANGS13 + ["EN", "IT"]
ALIASES = {"PT-BR": "PT", "PT_BR": "PT", "PTBR": "PT"}  # the train folder is PT (= PT-BR); add more on release day
BLIND = "test.blind.json"
SKIP_DIRS = {"trial", "tools", "baseline-results", ".git"}


def lang_code(folder):
    """Language code (prompts, ban, spans) of a data folder name: 'PT-BR' -> 'PT', 'fr' -> 'FR'."""
    f = folder.strip().upper()
    if f in ALIASES:
        return ALIASES[f]
    if f in ALL15:
        return f
    head = f.replace("_", "-").split("-")[0]
    return head if head in ALL15 else f


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_blind_files(base, max_depth=3):
    """{folder: path} of the <folder>/test.blind.json files under base: the shallowest level that has any (one
    folder per language, e.g. par-parseme/FR/ or a GitLab clone root, or a test/ subfolder), never under trial/ or
    tools/. Two files with the same folder name at that level: the first in sorted path order is kept."""
    base = Path(base)
    if not base.is_dir():
        return {}
    by_depth = {}
    for p in sorted(base.rglob(BLIND)):
        rel = p.relative_to(base).parts
        if len(rel) < 2 or len(rel) - 1 > max_depth or any(x.lower() in SKIP_DIRS for x in rel[:-1]):
            continue
        by_depth.setdefault(len(rel), {}).setdefault(p.parent.name, p)
    return by_depth[min(by_depth)] if by_depth else {}


def blind_problems(items):
    """Format problems of a blind file's content (empty = fine)."""
    if not isinstance(items, list) or not items:
        return ["not a non-empty list"]
    probs = []
    for i, it in enumerate(items):
        if not isinstance(it, dict) or not isinstance(it.get("source_sent_id"), str) \
                or not isinstance(it.get("raw_text"), str):
            probs.append(f"item {i}: needs string source_sent_id and raw_text")
            if len(probs) > 5:
                break
    ids = [it.get("source_sent_id") for it in items if isinstance(it, dict)]
    if len(set(ids)) != len(ids):
        probs.append(f"{len(ids) - len(set(ids))} duplicate source_sent_id")
    return probs


def stage(found, dest, source, expected=ALL15):
    """Copy the blind files to dest/<folder>/test.blind.json and write dest/input_manifest.json. Returns the
    manifest (folders, codes, counts, sha256, missing expected languages, problems)."""
    dest = Path(dest)
    man = {"source": source, "folders": {}, "problems": []}
    codes = {}
    for folder, path in sorted(found.items()):
        items = data.read_json(path)
        probs = blind_problems(items)
        code = lang_code(folder)
        if code in codes:
            probs.append(f"language code {code} also used by folder {codes[code]}")
        codes[code] = folder
        out = dest / folder / BLIND
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)
        man["folders"][folder] = {"lang": code, "n": len(items) if isinstance(items, list) else 0,
                                  "sha256": sha256_file(out), "problems": probs, "known_lang": code in ALL15}
        man["problems"] += [f"{folder}: {p}" for p in probs]
    man["missing_expected"] = [l for l in expected if l not in codes]
    man["unexpected"] = [f for f, v in man["folders"].items() if v["lang"] not in expected]
    data.write_json(dest / "input_manifest.json", man)
    return man


def staged(dest):
    """{folder: (lang code, items)} of a staged input dir (written by `stage`)."""
    man = data.read_json(Path(dest) / "input_manifest.json")
    return {f: (v["lang"], data.read_json(Path(dest) / f / BLIND)) for f, v in sorted(man["folders"].items())}


# ------------------------------------------------------------------ release-day test files

def _from_hf_dataset(repo, token, tmp):
    from huggingface_hub import snapshot_download
    local = snapshot_download(repo_id=repo, repo_type="dataset", token=token, local_dir=str(tmp),
                              allow_patterns=["*/test.blind.json", "*/*/test.blind.json"])
    return find_blind_files(local)


def locate_test(tcfg, token=None, tmp=None, log=print):
    """(source, {folder: path}) of the blind test files, trying the sources of tcfg["order"]; ("", {}) if none."""
    tmp = Path(tmp or "/tmp/ff_test_input")
    for src in tcfg.get("order", ["env", "hf", "gitlab"]):
        try:
            if src == "env":
                d = os.environ.get("FF_TEST_DIR")
                found = find_blind_files(d) if d else {}
            elif src == "hf":
                if not tcfg.get("hf_dataset"):
                    continue
                found = _from_hf_dataset(tcfg["hf_dataset"], token, tmp / "hf")
            elif src == "gitlab":
                found = find_blind_files(data.DATA)
            else:
                log(f"[input] unknown source {src}")
                continue
        except Exception as e:  # 401/404 (dataset not created yet), network
            log(f"[input] source {src}: {type(e).__name__}: {str(e)[:200]}")
            continue
        log(f"[input] source {src}: {len(found)} blind file(s) {sorted(found)}")
        if found:
            return src, found
    return "", {}


# ------------------------------------------------------------------ labelled data and rehearsal

def labelled_items(langs=LANGS13, trial_langs=("EN", "FR")):
    """[(lang, gold item)] = usable train items of the 13 languages + the organizers' labelled trial items (EN has
    no other labelled data), deduplicated by (lang, source_sent_id), in a fixed order."""
    out, seen = [], set()

    def add(lang, its):
        for it in data.usable(its):
            k = (lang, it["source_sent_id"])
            if k not in seen:
                seen.add(k)
                out.append((lang, it))

    for l in langs:
        add(l, data.read_json(data.split_paths(l, "train")[0]))
    for l in trial_langs or ():
        d = data.DATA / "trial" / l
        for name in ("train.json", "test.json"):
            if (d / name).exists():
                add(l, data.read_json(d / name))
    return out


def labelled_digest(pairs):
    """sha256 of the (lang, sid, text, raw_text) list: identifies the exact training data of the uploaded tagger."""
    canon = json.dumps([[l, it["source_sent_id"], it["text"], it["raw_text"]] for l, it in pairs], ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def rehearsal_items(rcfg):
    """{folder: [blind items]}: n_per_lang train sentences per language (data.sample with `seed`, the same draw as
    common.sample_items, so the c1 scorer can score them) + the organizers' trial blind files of `trial_langs` that
    are not already a folder (EN)."""
    out = {}
    for l in rcfg.get("langs", LANGS13):
        pool = data.usable(data.read_json(data.split_paths(l, "train")[0]))
        out[l] = data.to_blind(data.sample(pool, rcfg.get("n_per_lang", 50), rcfg.get("seed", 42)))
    for l in rcfg.get("trial_langs", ["EN"]):
        f = data.DATA / "trial" / l / BLIND
        if l not in out and f.exists():
            out[l] = data.read_json(f)
    return out


def write_rehearsal(rcfg, dest):
    """Write the rehearsal set in the release-day layout, then stage it like a real test (input_manifest.json)."""
    tmp = Path(dest).parent / (Path(dest).name + "_src")
    found = {}
    for folder, items in rehearsal_items(rcfg).items():
        p = tmp / folder / BLIND
        data.write_json(p, items)
        found[folder] = p
    man = stage(found, dest, "rehearsal", expected=list(found))
    shutil.rmtree(tmp, ignore_errors=True)
    return man
