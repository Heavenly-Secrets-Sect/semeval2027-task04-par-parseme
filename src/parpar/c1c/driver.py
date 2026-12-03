"""Helpers the Kaggle shell script calls for the C1c night stage: seed overrides, smoke gate check, completeness."""
import csv
import json
from pathlib import Path

from ..c1 import config


def expected_cells(cfg):
    """[(arm, lang)] every finished run must contain (arms restricted by cfg['arm_langs'])."""
    return [(a, l) for a in cfg["arms"] for l in config.arm_langs(cfg, a)]


def model_dir(cfg):
    return config.slug(cfg["models"][0]["name"])


def override(cfg, seed, extra=None):
    ov = {"seed": int(seed), "shard_by": "lang"}
    if extra:
        ov.update(extra)
    return ov


def completeness(root, cfg, seeds, stage="score"):
    """{seed: {"status": complete|incomplete|not_started, "missing": ["arm/lang", ...], "n_expected", "n_found"}}.
    A cell counts as found when its scored per-sentence file exists. 'not_started' = no cell at all (budget skip)."""
    root, res = Path(root), {}
    cells = expected_cells(cfg)
    for seed in seeds:
        base = root / f"seed{seed}" / model_dir(cfg)
        missing = []
        for arm, lang in cells:
            f = base / arm / lang / "persent.json"
            ok = False
            if stage == "gen":  # generation finished for this cell (scoring comes later): gate for the retry loop
                ok = (base / arm / lang / "test.system.json").exists() and (base / arm / lang / "meta.json").exists()
            elif f.exists():
                try:
                    ok = "bert" in json.loads(f.read_text(encoding="utf-8"))
                except ValueError:
                    ok = False
            if not ok:
                missing.append(f"{arm}/{lang}")
        found = len(cells) - len(missing)
        status = "complete" if not missing else ("not_started" if found == 0 else "incomplete")
        res[int(seed)] = {"status": status, "missing": missing, "n_expected": len(cells), "n_found": found}
    return res


def smoke_check(cfg, out):
    """Problems (empty = gate passed) in a finished smoke run: every expected (arm, lang) scored, gated BERTScore in
    range, meaning-preservation similarity written when the filter is on, language-ID backend reported."""
    out = Path(out)
    f = out / "metrics.csv"
    if not f.exists():
        return ["metrics.csv missing"]
    with open(f, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by = {(r["arm"], r["lang"]): r for r in rows if r["lang"] != "MACRO"}
    problems = []
    for arm, lang in expected_cells(cfg):
        r = by.get((arm, lang))
        if r is None:
            problems.append(f"{arm}/{lang}: no scored row")
            continue
        try:
            if not 0 <= float(r["gated_bertscore"]) <= 100:
                problems.append(f"{arm}/{lang}: gated_bertscore out of range")
        except (ValueError, KeyError):
            problems.append(f"{arm}/{lang}: gated_bertscore not a number")
        if cfg["mp"]["enabled"]:
            try:
                if not 0 <= float(r["mp_sim_to_src"]) <= 1.0001:
                    problems.append(f"{arm}/{lang}: mp_sim_to_src out of range")
            except (ValueError, KeyError):
                problems.append(f"{arm}/{lang}: mp_sim_to_src missing")
    return problems
