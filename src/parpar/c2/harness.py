"""Session harness (mandatory since the Task 12 c2-r2 loss): absolute deadline, start-or-skip rule from measured
priors, atomic partial zips that survive a Kaggle kill. Pure python, no torch.

HARD_STOP = SESSION_T0 + (BUDGET_HOURS - 1.25) h. A job may start only if now + 1.3 x its estimated duration stays
before HARD_STOP; the estimate is the mean measured duration of earlier jobs of the same kind (failed jobs count too),
else the configured prior."""
import os
import time
import zipfile
from fnmatch import fnmatch
from pathlib import Path

MARGIN_H = 1.25
SAFETY = 1.3
# results/logs only: never task data, HF caches, weights or adapters
ZIP_EXCLUDE = ["sharedtask-data/*", "par-parseme/*", "*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt", "*.gguf",
               "*/adapter/*", "*/.cache/*", "hf_cache/*", "*.tmp"]


def hard_stop(t0, budget_hours, margin_hours=MARGIN_H):
    """Epoch seconds after which no work may run."""
    return float(t0) + (float(budget_hours) - margin_hours) * 3600.0


def session_bounds(env=None):
    """(t0, budget_hours, hard_stop) from the environment set at the very top of run_kaggle.sh."""
    env = os.environ if env is None else env
    t0 = float(env.get("SESSION_T0") or time.time())
    budget = float(env.get("BUDGET_HOURS") or 9)
    hs = float(env["HARD_STOP"]) if env.get("HARD_STOP") else hard_stop(t0, budget)
    return t0, budget, hs


class Priors:
    """Duration estimates per job kind: mean of measured durations (failures included), else the configured prior."""

    def __init__(self, defaults):
        self.defaults, self.measured = dict(defaults), {}

    def add(self, kind, seconds):
        self.measured.setdefault(kind, []).append(float(seconds))

    def est(self, kind, fallback=600.0):
        m = self.measured.get(kind)
        if m:
            return sum(m) / len(m)
        return float(self.defaults.get(kind, fallback))

    def to_json(self):
        return {"defaults": self.defaults, "measured": self.measured}


def can_start(now, est_s, hard_stop_s, safety=SAFETY):
    """True if a job estimated at est_s seconds would end before HARD_STOP with the safety factor."""
    return now + safety * float(est_s) <= hard_stop_s


def excluded(rel, patterns=ZIP_EXCLUDE):
    rel = rel.replace(os.sep, "/")
    return any(fnmatch(rel, p) or fnmatch("/" + rel, "*/" + p) for p in patterns)


def zip_dir_atomic(src, dest, patterns=ZIP_EXCLUDE, max_file_mb=200):
    """Zip `src` into `dest` atomically: write a temp file in the same directory (name not ending in .zip, so a
    fetcher never takes a half-written file), then os.replace. Skips excluded paths and files over max_file_mb.
    Returns the number of files written."""
    src, dest = Path(src), Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.tmp"
    n = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(src))
            if excluded(rel, patterns) or p.resolve() == dest.resolve():
                continue
            try:
                if p.stat().st_size > max_file_mb * 1024 * 1024:
                    continue
                z.write(p, rel)
                n += 1
            except OSError:  # file vanished or is being written: the next zip takes it
                continue
    os.replace(tmp, dest)
    return n


def fmt_h(seconds):
    return f"{seconds / 3600:.2f}h"


def main(argv=None):
    """python -m parpar.c2.harness zip <src> <dest>  |  hardstop <t0> <budget_hours>"""
    import sys
    a = sys.argv[1:] if argv is None else argv
    if a and a[0] == "zip":
        print(zip_dir_atomic(a[1], a[2]))
    elif a and a[0] == "hardstop":
        print(int(hard_stop(float(a[1]), float(a[2]))))
    else:
        print(main.__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
