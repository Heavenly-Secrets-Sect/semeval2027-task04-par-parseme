"""C1 configuration: JSON file merged over DEFAULTS (everything tunable lives in configs/)."""
import copy
import json

LANGS13 = "FR KA EL HE JA LV FA PL PT RO SL SV UK".split()
A1, A2, A3, A4 = "a1_zeroshot", "a2_fewshot", "a3_ban", "a4_rerank"
A4_NOBT, A4_NODIV = "a4_nobt", "a4_nodiv"  # ablations that reuse a4's candidate pool (no extra GPU)
RERANK_ARMS = (A4, A4_NOBT, A4_NODIV)
# C1b arms (see cycles.md C1b): a repaired few-shot prompt and a zero-shot base for ban and rerank
A2B, Z3, Z4, Z4_NODIV = "a2b_fewshot_fixed", "z3_zs_ban", "z4_zs_rerank", "z4_nodiv"
Z_RERANK_ARMS = (Z4, Z4_NODIV)
# C1c arms (see cycles.md C1c): language-specific prompts, more candidates, meaning-preservation filter. All zero-shot + ban.
H1, H2 = "h1_hint_local", "h2_meaning_guide"                       # prompt variants (hints.py), greedy under the ban
C2, C8, C3 = "c2_n4_rerank", "c1_n8_rerank", "c3_n8_simfilter"      # share ONE pool of greedy + n sampled, owned by C8
F1 = "f1_zs_simfilter"                                              # z3 greedy, resample only when the filter rejects it
HINT_ARMS = {H1: "local", H2: "meaning"}
C_POOL_ARMS = (C2, C8, C3)
# C2 arms (see cycles.md C2): z3 decoding (zero-shot prompt with the span hint + hard ban) with the span taken from an
# encoder tagger (out-of-fold), an ORACLE lexicon of the other gold annotations then the tagger (oracle_lex_tagger:
# upper bound like ban_gold, never a system), or the gold [[ ]] marks (oracle); and QLoRA-SFT
# decoding (plain zero-shot prompt as trained, no hint) without and with the tagger-span ban. Span files: cfg["span_files"].
BAN_TAGGER, BAN_LEX, BAN_GOLD, BAN_MDEB = "ban_tagger", "oracle_lex_tagger", "ban_gold", "ban_tagger_mdeb"
SFT_ZS, SFT_BAN = "sft_zs", "sft_ban_tagger"
HINT_BAN_ARMS = (BAN_TAGGER, BAN_LEX, BAN_GOLD, BAN_MDEB)   # prompt with "Idiom to remove: <span>" + ban, like z3
SFT_ARMS = (SFT_ZS, SFT_BAN)
C2_SIMPLE_ARMS = HINT_BAN_ARMS + SFT_ARMS
ZERO_SHOT_ARMS = (A1, Z3, Z4, Z4_NODIV, H1, H2, C2, C8, C3, F1) + C2_SIMPLE_ARMS
SPAN_ARMS = (A3, A4, A4_NOBT, A4_NODIV, Z3, Z4, Z4_NODIV, H1, H2, C2, C8, C3, F1)  # arms that need the extracted idiom span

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
    "arm_langs": {},  # C1c: arm -> languages it is run on (default: all of "langs")
    "weak_langs": [],  # C1c: languages the per-arm "weak mean" is taken over
    "mp": {"enabled": False, "embedder": "intfloat/multilingual-e5-base", "prefix": "query: ",
           "fallback_embedder": "sentence-transformers/LaBSE", "percentile": 10, "neg_percentile": 90,
           "floor": 0.5, "cap": 0.95, "min_refs": 15, "max_items": 100, "exclude_seeds": [42, 123, 2024],
           "threshold_file": ""},  # meaning-preservation filter: threshold chosen on TRAIN only (c1c/mp.py)
    "judge_enabled": True,  # C1c: False = no judge phase (the shell script skips it)
    "bt": {"enabled": True},  # back-translation verifier (C1b: off, AUC 0.56 in C1)
    "shard_by": "model",  # "lang": the two GPU processes split the languages (one generator per process)
    "shot_filter": {"clean_only": False},  # C1b a2b: keep only shots whose reference removes the idiom
    "embedder": "sentence-transformers/LaBSE",
    "lid": ["lid218", "glotlid"],
    "calib": {"enabled": True, "n_per_lang": 20},
    "kill": {"wrong_lang_max": 0.20, "judge_auc_min": 0.85, "langs": ["KA", "HE", "FA"]},
    "models": [], "judges": [],
    "span_files": {},  # C2: arm -> JSON file {lang|sid: {"span", "forms"}} (tagger / lexicon spans, out-of-fold)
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


def arm_langs(cfg, arm):
    """Languages an arm is run on (C1c restricts the prompt/pool arms to the weak languages)."""
    allowed = cfg.get("arm_langs", {}).get(arm)
    return [l for l in cfg["langs"] if allowed is None or l in allowed]
