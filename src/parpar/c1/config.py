"""C1 configuration: JSON file merged over DEFAULTS (everything tunable lives in configs/)."""
import copy
import json

LANGS13 = "FR KA EL HE JA LV FA PL PT RO SL SV UK".split()
A1, A2, A3, A4 = "a1_zeroshot", "a2_fewshot", "a3_ban", "a4_rerank"
A4_NOBT, A4_NODIV = "a4_nobt", "a4_nodiv"  # ablations that reuse a4's candidate pool (no extra GPU)
RERANK_ARMS = (A4, A4_NOBT, A4_NODIV)

DEFAULTS = {
    "id": "c1", "cycle": "C1", "seed": 42, "split": "train", "langs": LANGS13, "n_per_lang": 50,
    "n_shots": 5, "shot_style": "creative", "max_new_tokens": 96, "gen_batch": 8, "cand_batch": 2,
    "n_candidates": 8, "temperature": 0.8, "top_p": 0.95,
    "arms": [A1, A2, A3, A4, A4_NOBT, A4_NODIV],
    "idiom_source": "llm",  # llm = blind-realistic first pass; gold = use [[ ]] marks (upper bound)
    "ban": {"min_len": 3, "min_len_cjk": 2, "min_first_piece": 3, "protect_source_words": True},
    "rerank": {"sim_floor": 0.70, "bt_floor": 0.0, "w_sim": 0.5, "w_bt": 0.3, "w_div": 0.2},
    "steering": {"enabled": False, "layer_frac": 0.5, "alphas": [0.1, 0.25, 0.5, 1.0],
                 "pairs_per_lang": 6, "warn_alpha": 0.5, "degeneration_pp": 10},
    "embedder": "sentence-transformers/LaBSE",
    "lid": ["lid218", "glotlid"],
    "calib": {"enabled": True, "n_per_lang": 20},
    "kill": {"wrong_lang_max": 0.20, "judge_auc_min": 0.85, "langs": ["KA", "HE", "FA"]},
    "models": [], "judges": [],
}


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path, overrides=None):
    with open(path, encoding="utf-8") as f:
        cfg = merge(DEFAULTS, json.load(f))
    if overrides:
        cfg = merge(cfg, overrides)
    if cfg["steering"]["enabled"]:
        cfg["arms"] = cfg["arms"] + [steer_arm(a) for a in cfg["steering"]["alphas"]]
    if not cfg["models"]:
        raise ValueError("config has no models")
    return cfg


def steer_arm(alpha):
    return f"a5_steer_a{alpha}"


def is_steer(arm):
    return arm.startswith("a5_steer_a")


def steer_alpha(arm):
    return float(arm.rsplit("_a", 1)[1])


def slug(name):
    return "".join(c if c.isalnum() or c in ".-" else "_" for c in name)


def family(hf):
    h = hf.lower()
    for key, fam in (("qwen", "qwen"), ("gemma", "gemma"), ("aya", "cohere"), ("command", "cohere"),
                     ("mistral", "mistral"), ("llama", "llama"), ("smollm", "smollm"), ("phi", "phi")):
        if key in h:
            return fam
    return h.split("/")[-1]
